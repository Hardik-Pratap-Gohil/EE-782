import os
# For macOS - Add Homebrew binaries to PATH (required for pyaudio/portaudio)
os.environ["PATH"] += os.pathsep + "/opt/homebrew/bin"

import speech_recognition as sr
import threading
import time
from enum import Enum
from difflib import SequenceMatcher

class SystemState(Enum):
    IDLE = "idle"
    GUARD_MODE = "guard_mode"

class SpeechRecognizer:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = None  # will be created explicitly
        self.state = SystemState.IDLE
        self.listening = False
        self.stop_listening = None
        self.phrase_time_limit = 5
        self.needs_restart = False  # Flag to signal restart needed

        # Lock to serialize restarts and avoid races on microphone
        self.listener_lock = threading.Lock()

        # Configure recognizer settings
        self.recognizer.energy_threshold = 300  # Minimum audio energy to consider for recording
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8  # Seconds of silence to mark end of phrase

        # Create initial microphone and adjust for ambient noise once
        self._create_microphone_and_adjust()

        print("Ready for speech recognition")

    def _create_microphone_and_adjust(self):
        """Create a new Microphone instance and run short ambient adjustment."""
        try:
            # Create microphone
            self.microphone = sr.Microphone()
            # adjust for ambient noise (short duration to avoid long pauses)
            print("Adjusting for ambient noise...")
            with self.microphone as source:
                # Shorten duration to 1-2s depending on tolerance for startup delay
                self.recognizer.adjust_for_ambient_noise(source, duration=1.5)
        except Exception as e:
            print("Warning: failed to create/adjust Microphone:", e)
            # Keep microphone None so start_listening/restart will attempt to recreate
            self.microphone = None

    def fuzzy_match(self, text, target_words, threshold=0.6):
        """Fuzzy matching for command words with common misrecognitions"""
        # Common misrecognitions mapping
        word_variants = {
            'guard': ['card', 'god', 'gard', 'guards', 'yard', 'hard'],
            'mode': ['mod', 'made', 'mood', 'mold', 'node'],
            'on': ['an', 'own', 'one'],
            'off': ['of', 'rough', 'cough']
        }

        words = text.lower().split()
        matched_words = []

        for target in target_words:
            best_match = None
            best_score = 0

            # Check exact match first
            if target in words:
                matched_words.append(target)
                continue

            # Check known variants
            if target in word_variants:
                for variant in word_variants[target]:
                    if variant in words:
                        matched_words.append(target)
                        best_match = target
                        break
                if best_match:
                    continue

            # Fuzzy matching for each word in text
            for word in words:
                similarity = SequenceMatcher(None, target, word).ratio()
                if similarity > threshold and similarity > best_score:
                    best_score = similarity
                    best_match = target

            if best_match and best_score > threshold:
                matched_words.append(target)

        return matched_words

    def configure_for_mode(self):
        """Adjust speech recognition parameters based on current mode"""
        if self.state == SystemState.GUARD_MODE:
            # Guard mode: More sensitive, longer pauses for conversation
            self.recognizer.pause_threshold = 2.0  # Much longer silence before ending phrase
            self.recognizer.energy_threshold = 250  # More sensitive to pick up speech
            self.phrase_time_limit = None  # No time limit, only silence-based
            print("Speech parameters adjusted for GUARD MODE (conversation mode)")
            print(f"  - Pause threshold: {self.recognizer.pause_threshold}s")
            print(f"  - Phrase time limit: None (silence-based)")
        else:
            # Idle mode: Quick command detection
            self.recognizer.pause_threshold = 0.8  # Shorter pause for quick commands
            self.recognizer.energy_threshold = 300  # Standard sensitivity
            self.phrase_time_limit = 5  # 5 second limit for commands
            print("Speech parameters adjusted for IDLE MODE (command mode)")
            print(f"  - Pause threshold: {self.recognizer.pause_threshold}s")
            print(f"  - Phrase time limit: {self.phrase_time_limit}s")

    def restart_listener(self):
        """Restart the background listener with new parameters (safe against race conditions)."""
        # Serialize restarts so only one thread tries to stop/start at a time
        with self.listener_lock:
            # If there is an existing listener, ask it to stop and wait until it actually stops.
            if self.stop_listening is not None:
                print("Stopping current listener (waiting for it to release the microphone)...")
                try:
                    # Wait until background thread releases the mic
                    self.stop_listening(wait_for_stop=True)
                except Exception as e:
                    # Defensive: log and continue to attempt restart
                    print("Warning: stop_listening raised an exception while stopping:", e)

                # Small pause to be extra safe (mic release sometimes takes a short moment)
                time.sleep(0.15)

            # Attempt to create a fresh Microphone instance to avoid "already inside a context manager"
            try:
                self.microphone = sr.Microphone()
                # Optionally re-run a short ambient adjustment after recreating mic
                with self.microphone as source:
                    # short ambient adjust; change duration if you want longer calibration
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.8)
            except Exception as e:
                # If microphone creation fails, print and abort restart (keep current state)
                print("Failed to create new Microphone instance during restart:", e)
                self.microphone = None
                return

            print("Starting listener with new parameters...")
            # Try to start the background listener and handle assertion/race defensively
            try:
                self.stop_listening = self.recognizer.listen_in_background(
                    self.microphone,
                    self.speech_callback,
                    phrase_time_limit=self.phrase_time_limit
                )
                self.needs_restart = False
                print("Listener restarted successfully\n")
            except AssertionError as ae:
                # Defensive: if still overlapping, log and attempt a short-delay retry
                print("AssertionError while starting listener (mic still busy). Retrying shortly...", ae)
                time.sleep(0.4)
                try:
                    # Recreate mic & retry once
                    self.microphone = sr.Microphone()
                    with self.microphone as source:
                        self.recognizer.adjust_for_ambient_noise(source, duration=0.6)
                    self.stop_listening = self.recognizer.listen_in_background(
                        self.microphone,
                        self.speech_callback,
                        phrase_time_limit=self.phrase_time_limit
                    )
                    self.needs_restart = False
                    print("Listener restarted successfully on retry\n")
                except Exception as e:
                    print("Failed to restart listener on retry:", e)
                    self.stop_listening = None

    def process_command(self, text):
        """Process recognized text for commands with robust fuzzy matching"""
        text_lower = text.lower().strip()

        # Define command patterns
        guard_on_words = ['guard', 'mode', 'on']
        guard_off_words = ['guard', 'mode', 'off']

        # Check for guard mode on
        matched_on = self.fuzzy_match(text_lower, guard_on_words)
        if len(matched_on) >= 2 and ('guard' in matched_on or 'mode' in matched_on):
            # Additional check: ensure we have guard/mode + on combination
            has_guard_or_mode = 'guard' in matched_on or 'mode' in matched_on
            has_on = 'on' in matched_on

            if has_guard_or_mode and has_on and self.state != SystemState.GUARD_MODE:
                self.state = SystemState.GUARD_MODE
                self.configure_for_mode()  # Reconfigure for conversation mode
                self.needs_restart = True  # Signal restart needed
                print(f">>> COMMAND DETECTED: Guard Mode ACTIVATED")
                print(f"    Matched words: {matched_on} from '{text}'")
                return True

        # Check for guard mode off
        matched_off = self.fuzzy_match(text_lower, guard_off_words)
        if len(matched_off) >= 2 and ('guard' in matched_off or 'mode' in matched_off):
            has_guard_or_mode = 'guard' in matched_off or 'mode' in matched_off
            has_off = 'off' in matched_off

            if has_guard_or_mode and has_off and self.state != SystemState.IDLE:
                self.state = SystemState.IDLE
                self.configure_for_mode()  # Reconfigure for command mode
                self.needs_restart = True  # Signal restart needed
                print(f">>> COMMAND DETECTED: Guard Mode DEACTIVATED")
                print(f"    Matched words: {matched_off} from '{text}'")
                return True

        return False

    def speech_callback(self, recognizer, audio):
        """Callback function for continuous listening"""
        try:
            # Use Google's speech recognition
            text = recognizer.recognize_google(audio, language='en-US')

            if self.state == SystemState.GUARD_MODE:
                print(f"[GUARD MODE] Heard: '{text}'")
            else:
                print(f"Heard: '{text}'")

            # Check for commands
            command_detected = self.process_command(text)

            if not command_detected:
                print(f"Current state: {self.state.value}")

        except sr.UnknownValueError:
            # Speech was unintelligible - ignore
            pass
        except sr.RequestError as e:
            print(f"Error with speech recognition service: {e}")
        except Exception as ex:
            # Catch-all to avoid background thread dying silently
            print("Unexpected error in speech_callback:", ex)

    def start_listening(self):
        """Start continuous speech recognition (safe initialization)."""
        self.listening = True
        self.configure_for_mode()  # Set initial parameters based on mode

        # Ensure we have a fresh microphone for the background listener
        if self.microphone is None:
            self._create_microphone_and_adjust()

        print("Starting continuous speech recognition...")
        print("Say 'Guard Mode on' to activate guard mode")
        print("Say 'Guard Mode off' to deactivate guard mode")
        print("Press Ctrl+C to stop\n")

        # Start listening in the background with current parameters
        try:
            self.stop_listening = self.recognizer.listen_in_background(
                self.microphone,
                self.speech_callback,
                phrase_time_limit=self.phrase_time_limit
            )
        except AssertionError as ae:
            # If the microphone is unexpectedly busy, try a short retry
            print("AssertionError on initial listen_in_background, retrying shortly...", ae)
            time.sleep(0.3)
            # recreate mic and try again
            self._create_microphone_and_adjust()
            self.stop_listening = self.recognizer.listen_in_background(
                self.microphone,
                self.speech_callback,
                phrase_time_limit=self.phrase_time_limit
            )

    def stop_listening_func(self):
        """Stop continuous speech recognition"""
        # Use lock to avoid races if a restart is in progress
        with self.listener_lock:
            if self.stop_listening is not None:
                try:
                    # Wait for background listener to stop cleanly
                    self.stop_listening(wait_for_stop=True)
                except Exception as e:
                    print("Warning: exception while stopping listener:", e)
                finally:
                    self.stop_listening = None
            self.listening = False
            print("Speech recognition stopped")

def main():
    """Main loop for testing speech recognition functionality"""
    speech_recognizer = SpeechRecognizer()

    try:
        speech_recognizer.start_listening()

        # Keep the main thread alive and handle restarts
        while speech_recognizer.listening:
            # Check if restart is needed (triggered by mode change)
            if speech_recognizer.needs_restart:
                # Call restart (this will block briefly while it stops/starts)
                speech_recognizer.restart_listener()

            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nShutting down...")
        speech_recognizer.stop_listening_func()
        print("Speech recognition terminated")
    except Exception as e:
        print("Fatal exception in main loop:", e)
        speech_recognizer.stop_listening_func()

if __name__ == "__main__":
    # Required packages:
    # pip install SpeechRecognition pyaudio
    main()
