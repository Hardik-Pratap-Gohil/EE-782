"""
main_guard_fixed.py

Corrected main file for the AI Room Guard system. This version fixes
printing/indentation issues and keeps the same integration logic as the
previous version but with clean, single-line print statements and consistent
4-space indentation throughout.

Usage:
    python main_guard_fixed.py [--gemini-key KEY] [--enroll NAME IMAGEDIR] [--camera N]

Note: this file assumes the helper modules exist with the expected APIs and
will raise clear ImportError/AttributeError if they do not.
"""

import argparse
import os
import time
import threading
from typing import Any, Optional, Tuple

import cv2
import numpy as np

# Strict imports (must exist)
from face_guard import (
    load_embeddings,
    match_embedding,
    save_snapshot,
    log_event,
    THRESHOLD,
    EMB_FILE,
    save_embeddings,
    enroll_from_dir as _enroll_from_dir,
)
from SpeechRecognition import SpeechRecognizer, SystemState
from TexttoSpeech import SimpleTTS, VoiceMode
from conversational_agent import ConversationalGuardAgent, EscalationLevel


class IntegratedGuardSystem:
    """Integrated guard system with fixed printing/indentation.

    This class assumes strict availability of helper modules and does not
    provide fallback implementations.
    """

    def __init__(self, gemini_api_key: Optional[str] = None, camera_index: int = 0):
        self.gemini_api_key = gemini_api_key
        self.camera_index = camera_index

        # Initialize core components
        self.tts = SimpleTTS()
        self.speech_recognizer = SpeechRecognizer()
        self.agent = ConversationalGuardAgent(api_key=gemini_api_key)

        # Load face database
        self.face_db = load_embeddings(EMB_FILE)
        if not self.face_db:
            print("[!] WARNING: No enrolled faces found. Use enrollment utilities.")
        else:
            print("[+] Loaded enrolled faces:", list(self.face_db.keys()))

        # State variables
        self.guard_active = False
        self.in_conversation = False
        self.waiting_for_response = False

        self.last_detection_time = 0.0
        self.last_speech_time = 0.0

        # Tunables
        self.conversation_timeout = 30.0
        self.response_timeout = 12.0

        # Thread-safety for captured speech
        self.running = False
        self.last_intruder_speech: Optional[str] = None
        self.speech_lock = threading.Lock()

        # Wrap speech callback
        self._setup_speech_capture()

    def _setup_speech_capture(self):
        """Enhance the recognizer callback to capture intruder replies

        The original SpeechRecognizer should provide a `speech_callback` attribute
        which will be called by its internal listener. Replace or wrap that
        callback to also capture transcribed speech while preserving command
        detection behavior.
        """
        original_cb = getattr(self.speech_recognizer, "speech_callback", None)

        def enhanced_callback(recognizer, audio):
            # If we are in an active conversation and expecting a reply,
            # try to transcribe this audio and store it for the agent
            if self.guard_active and self.in_conversation and self.waiting_for_response:
                try:
                    text = recognizer.recognize_google(audio, language="en-US")
                    print("[Speech DEBUG] Captured speech (raw):", text)

                    if not self._is_own_speech(text):
                        with self.speech_lock:
                            self.last_intruder_speech = text
                            print("[Speech] Intruder speech captured:", text)
                    else:
                        print("[Speech DEBUG] Filtered as own TTS or short guard phrase.")
                except Exception as e:
                    print("[Speech DEBUG] Intruder transcription failed:", e)

            # Call original callback (keeps command handling working)
            if callable(original_cb):
                try:
                    original_cb(recognizer, audio)
                except Exception as e:
                    print("[Speech DEBUG] Original callback failed:", e)

        # Assign enhanced callback back to recognizer
        self.speech_recognizer.speech_callback = enhanced_callback

    def _is_own_speech(self, text: str) -> bool:
        """Heuristic to reduce TTS bleed-through being treated as intruder speech."""
        t = (text or "").lower().strip()
        short_phrases = [
            "guard mode",
            "hello",
            "who are you",
            "welcome back",
            "recognized",
            "security alert",
        ]
        for p in short_phrases:
            if p in t:
                return True

        # Try to compare with agent's last utterance if available
        last_agent = None
        try:
            if hasattr(self.agent, "get_conversation_history"):
                hist = self.agent.get_conversation_history()
                if hist:
                    last_agent = hist[-1][1]
            elif hasattr(self.agent, "_agent") and hasattr(self.agent._agent, "conversation_history"):
                hist = getattr(self.agent._agent, "conversation_history")
                if hist:
                    last_agent = hist[-1][1]
        except Exception:
            last_agent = None

        if last_agent:
            from difflib import SequenceMatcher
            sim = SequenceMatcher(None, t, last_agent.lower()).ratio()
            if sim > 0.55:
                return True

        return False

    def reset_agent(self):
        """Reset or recreate the conversational agent to clear history/state."""
        try:
            if hasattr(self.agent, "reset"):
                self.agent.reset()
                return
            if hasattr(self.agent, "_agent") and hasattr(self.agent._agent, "conversation_history"):
                try:
                    self.agent._agent.conversation_history = []
                    if hasattr(self.agent._agent, "escalation_level"):
                        lvl = getattr(self.agent._agent, "escalation_level")
                        try:
                            if hasattr(lvl, "value"):
                                self.agent._agent.escalation_level = type(lvl)(0)
                            else:
                                self.agent._agent.escalation_level = 0
                        except Exception:
                            pass
                    return
                except Exception:
                    pass
        except Exception:
            pass

        # Fallback to full re-instantiation if above strategies didn't work
        self.agent = ConversationalGuardAgent(api_key=self.gemini_api_key)

    def _parse_agent_response(self, resp: Any) -> Tuple[str, bool, Optional[Any]]:
        """Normalize agent responses into (text, accepted_bool, metadata)."""
        next_text = ""
        accepted = False
        metadata = None

        if isinstance(resp, dict):
            next_text = resp.get("response") or resp.get("text") or ""
            accepted = bool(resp.get("accepted") or resp.get("accept") or False)
            metadata = resp.get("metadata") or resp.get("status") or None
            return str(next_text), accepted, metadata

        if isinstance(resp, (list, tuple)):
            if len(resp) == 3:
                next_text, accepted, metadata = resp
            elif len(resp) == 2:
                next_text, accepted = resp
                metadata = None
            elif len(resp) == 1:
                next_text = resp[0]
                accepted = False
            else:
                next_text = " ".join(str(x) for x in resp)
                accepted = False

            if isinstance(accepted, (int, float)):
                accepted = bool(accepted)
            return str(next_text), bool(accepted), metadata

        # Fallback stringify
        return str(resp or ""), False, None

    def _get_agent_escalation_value(self) -> Optional[int]:
        """Attempt to read an integer escalation level from the agent."""
        try:
            lvl = None
            if hasattr(self.agent, "escalation_level"):
                lvl = getattr(self.agent, "escalation_level")
            elif hasattr(self.agent, "_agent") and hasattr(self.agent._agent, "escalation_level"):
                lvl = getattr(self.agent._agent, "escalation_level")

            if lvl is None:
                return None
            if hasattr(lvl, "value"):
                return int(lvl.value)
            if isinstance(lvl, int):
                return int(lvl)
            return int(lvl)
        except Exception:
            return None

    def start(self):
        """Start speech listener and video capture loop."""
        print("Starting speech recognition in background.")
        print("Say 'Guard Mode on' to activate and 'Guard Mode off' to deactivate.")
        self.running = True
        self.speech_recognizer.start_listening()

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("[!] Cannot open camera index:", self.camera_index)
            return

        try:
            while self.running:
                # Handle guard mode changes from speech recognizer state
                if self.speech_recognizer.state == SystemState.GUARD_MODE and not self.guard_active:
                    self.guard_active = True
                    self.reset_agent()
                    self.tts.speak("Guard mode activated. Monitoring the room.", mode=VoiceMode.NORMAL)
                    log_event("GUARD_MODE_ACTIVATED")
                    print("[SYSTEM] GUARD MODE ACTIVE")

                if self.speech_recognizer.state == SystemState.IDLE and self.guard_active:
                    self.guard_active = False
                    self.in_conversation = False
                    self.waiting_for_response = False
                    self.reset_agent()
                    self.tts.speak("Guard mode deactivated.", mode=VoiceMode.NORMAL)
                    log_event("GUARD_MODE_DEACTIVATED")
                    print("[SYSTEM] GUARD MODE INACTIVE")

                # Safe restart if recognizer asks for it
                if getattr(self.speech_recognizer, "needs_restart", False):
                    try:
                        self.speech_recognizer.restart_listener()
                        print("[Speech] Restarted listener")
                    except Exception as e:
                        print("[WARN] Failed to restart listener:", e)

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue

                # Prepare smaller RGB frame for face_recognition
                small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

                try:
                    import face_recognition
                    locs = face_recognition.face_locations(rgb)
                    encs = face_recognition.face_encodings(rgb, locs)
                except Exception:
                    locs, encs = [], []

                trusted_names = []
                unknowns = []

                for (t, r, b, l), enc in zip(locs, encs):
                    top, right, bottom, left = [v * 2 for v in (t, r, b, l)]
                    name, dist = match_embedding(enc, self.face_db)
                    if dist is not None and dist < THRESHOLD:
                        trusted_names.append(name)
                        label = f"{name} ({dist:.2f})"
                        color = (0, 255, 0)
                    else:
                        unknowns.append(True)
                        label = "Unknown"
                        color = (0, 0, 255)

                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                if self.guard_active:
                    self._handle_conversation_flow(trusted=trusted_names, unknown=unknowns, frame=frame)

                status_txt = "GUARD MODE: ACTIVE" if self.guard_active else "Guard Mode: Inactive"
                status_color = (0, 200, 0) if self.guard_active else (128, 128, 128)
                cv2.putText(frame, status_txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

                if self.in_conversation:
                    esc_val = self._get_agent_escalation_value()
                    esc_name = None
                    try:
                        if esc_val is not None:
                            esc_name = EscalationLevel(esc_val).name
                    except Exception:
                        esc_name = str(esc_val)

                    if esc_name:
                        cv2.putText(frame, f"In Conversation - {esc_name}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                    else:
                        cv2.putText(frame, "In Conversation", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

                    if self.waiting_for_response:
                        elapsed = int(time.time() - self.last_speech_time)
                        wait_text = f"Waiting for response ({elapsed}s / {int(self.response_timeout)}s)"
                        cv2.putText(frame, wait_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                cv2.imshow("AI Room Guard", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False
                    break

        except KeyboardInterrupt:
            print("Keyboard interrupt - shutting down.")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.stop()

    def stop(self):
        """Stop subsystems cleanly."""
        self.running = False
        try:
            self.speech_recognizer.stop_listening_func()
        except Exception:
            pass
        try:
            self.tts.quit()
        except Exception:
            pass
        log_event("SYSTEM_SHUTDOWN")
        print("System shutdown complete.")

    def _handle_conversation_flow(self, trusted: list, unknown: list, frame: np.ndarray):
        """Conversation flow management for detected faces."""
        now = time.time()

        if self.in_conversation and (now - self.last_detection_time) > self.conversation_timeout:
            print("[Conversation] Reset due to inactivity.")
            self.in_conversation = False
            self.waiting_for_response = False
            self.reset_agent()
            return

        if trusted:
            who = trusted[0]
            if not self.in_conversation or getattr(self, 'current_person_type', None) != 'trusted' or getattr(self, 'current_person_name', None) != who:
                self.current_person_type = 'trusted'
                self.current_person_name = who
                self.in_conversation = False
                self.waiting_for_response = False
                self.reset_agent()
                greeting = f"Hello {who}! Welcome back."
                print("[SYSTEM] Trusted detected:", who)
                self.tts.speak(greeting, mode=VoiceMode.FRIENDLY)
                log_event(f"TRUSTED_DETECTED: {who}")
                save_snapshot(frame, f"trusted_{who}")
                self.last_detection_time = now
            return

        if unknown:
            self.last_detection_time = now
            if not self.in_conversation:
                self.in_conversation = True
                self.current_person_type = 'unknown'
                self.current_person_name = None
                self.waiting_for_response = True
                self.last_speech_time = now
                try:
                    question = self.agent.start_conversation()
                except Exception:
                    question = getattr(self.agent, "get_initial_greeting", lambda: "Hello. Who are you and what brings you here?")()

                print("[Agent START]:", question)
                self.tts.speak(question, mode=VoiceMode.ALERT)
                log_event("CONVERSATION_STARTED: unknown_detected")
                save_snapshot(frame, "unknown_start")
                return

            if self.waiting_for_response:
                with self.speech_lock:
                    intruder_text = self.last_intruder_speech
                    self.last_intruder_speech = None

                if intruder_text:
                    print("[INTRUDER]", intruder_text)
                    try:
                        raw_resp = self.agent.analyze_and_respond(intruder_text)
                    except Exception as e:
                        print("[Agent ERROR] analyze_and_respond failed:", e)
                        raw_resp = ("I couldn't process that. Please repeat.", False, None)

                    next_text, accepted, metadata = self._parse_agent_response(raw_resp)

                    esc_val = self._get_agent_escalation_value() or 0
                    try:
                        lvl_threshold = getattr(EscalationLevel, 'LEVEL_2_SUSPICION').value
                    except Exception:
                        lvl_threshold = 2

                    vm = VoiceMode.FRIENDLY if esc_val <= lvl_threshold else VoiceMode.ALERT

                    print("[AGENT] Response:", next_text, "(accepted=", accepted, ", escalation=", esc_val, ")")
                    try:
                        self.tts.speak(next_text, mode=vm)
                    except Exception as e:
                        print("[TTS ERROR]", e)

                    log_event(f"AGENT_RESPONSE: accepted={accepted} escalation={esc_val} meta={metadata}")
                    save_snapshot(frame, f"agent_resp_lvl{esc_val}")

                    if accepted:
                        print("[Conversation] Accepted by agent; ending conversation.")
                        log_event("CONVERSATION_ACCEPTED")
                        self.in_conversation = False
                        self.waiting_for_response = False
                        self.reset_agent()
                        return

                    try:
                        max_alert_val = getattr(EscalationLevel, 'LEVEL_4_ALERT').value
                    except Exception:
                        max_alert_val = 4

                    if esc_val >= max_alert_val:
                        print("[ALERT] Maximum escalation reached!")
                        log_event("ESCALATION_MAX_REACHED")
                        self.in_conversation = False
                        self.waiting_for_response = False
                        self.reset_agent()
                        return

                    # Continue waiting for reply
                    self.waiting_for_response = True
                    self.last_speech_time = time.time()
                    return

                # Check response timeout
                if (time.time() - self.last_speech_time) > self.response_timeout:
                    print("[Conversation] No reply - asking agent to rephrase or escalate.")
                    fallback = None
                    try:
                        if hasattr(self.agent, '_agent') and hasattr(self.agent._agent, '_get_fallback_response'):
                            fallback = self.agent._agent._get_fallback_response()
                        elif hasattr(self.agent, '_get_fallback_response'):
                            fallback = self.agent._get_fallback_response()
                    except Exception:
                        fallback = None

                    if fallback:
                        try:
                            self.tts.speak(fallback, mode=VoiceMode.ALERT)
                            log_event("AGENT_FALLBACK_PROMPT")
                        except Exception:
                            pass

                    self.last_speech_time = time.time()
                    return

    def enroll_from_dir(self, name: str, images_dir: str) -> bool:
        """Enroll embeddings from a directory using face_guard utilities."""
        emb_list = _enroll_from_dir(name, images_dir)
        if not emb_list:
            print("[!] No valid images/embeddings found in:", images_dir)
            return False

        db = load_embeddings(EMB_FILE)
        db[name] = emb_list
        save_embeddings(db, EMB_FILE)
        print("[+] Enrolled", name, "with", len(emb_list), "embeddings")
        return True


def parse_args():
    p = argparse.ArgumentParser(description="AI Room Guard - main integration (fixed)")
    p.add_argument('--gemini-key', help='LLM API key (optional)')
    p.add_argument('--enroll', nargs=2, metavar=('NAME', 'IMAGEDIR'), help='Enroll NAME from IMAGEDIR then exit')
    p.add_argument('--camera', type=int, default=0, help='Camera index')
    return p.parse_args()


def main():
    args = parse_args()

    if args.enroll:
        name, images_dir = args.enroll
        system = IntegratedGuardSystem(gemini_api_key=args.gemini_key, camera_index=args.camera)
        ok = system.enroll_from_dir(name, images_dir)
        if ok:
            print("Enrollment complete.")
            return
        else:
            print("Enrollment failed.")
            return

    system = IntegratedGuardSystem(gemini_api_key=args.gemini_key, camera_index=args.camera)
    try:
        system.start()
    except Exception as e:
        print("Fatal error in main:", e)
        try:
            system.stop()
        except Exception:
            pass


if __name__ == '__main__':
    main()
