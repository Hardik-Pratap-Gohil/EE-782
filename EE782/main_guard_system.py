"""
main_guard_system.py - UPDATED WITH ENHANCED LLM

Key changes from original:
1. Updated process_intruder_response to handle 4-tuple return (added permission_granted)
2. Handle permission_granted flag in handle_intruder_speech
3. Everything else remains the same as original
"""

import os
import sys
import time
import threading
import cv2
import numpy as np
from collections import deque

# Import our modules
from EnhancedSpeechRecognition import EnhancedSpeechRecognizer, SystemState
from TexttoSpeech import SimpleTTS, VoiceMode
from VoiceEnrollment import VoiceEnrollment
from LLMConversationAgent import LLMConversationAgent, EscalationLevel
import face_recognition
import pickle

# Configuration
EMB_FILE = "embeddings.pkl"
SNAP_DIR = "snapshots"
RECOGNITION_THRESHOLD = 0.4
SMOOTH_WINDOW = 5
ACTION_COOLDOWN = 10.0
CONVERSATION_TIMEOUT = 30.0

# PERFORMANCE OPTIMIZATION SETTINGS
FRAME_SKIP = 3
DETECTION_SCALE = 0.25
DISPLAY_SCALE = 0.5


class AIRoomGuard:
    """Main AI Room Guard System with Conversation Context"""
    
    def __init__(self):
        """Initialize the guard system"""
        print("\n" + "="*70)
        print("🛡️  AI ROOM GUARD SYSTEM - EE782 Project")
        print("="*70 + "\n")
        
        # Initialize components
        print("Initializing components...")
        
        # 1. Text-to-Speech
        self.tts = SimpleTTS()
        print("✓ TTS initialized")
        
        # 2. Speech Recognition
        self.speech = EnhancedSpeechRecognizer()
        self.speech.on_command = self.handle_voice_command
        self.speech.on_enrollment_name = self.handle_enrollment_name
        self.speech.on_intruder_speech = self.handle_intruder_speech
        self.speech.on_trusted_speech = self.handle_trusted_speech
        print("✓ Speech recognition initialized")
        
        # 3. Voice Enrollment
        self.enrollment = VoiceEnrollment(tts=self.tts)
        print("✓ Voice enrollment initialized")
        
        # 4. LLM Conversation Agent (gets API key from environment)
        self.llm_agent = LLMConversationAgent(
            api_key=None,  # Will use GEMINI_API_KEY from environment
            tts=self.tts
        )
        print("✓ LLM agent initialized")
        
        # System state
        self.guard_active = False
        self.enrolling = False
        self.in_conversation = False
        self.in_trusted_conversation = False
        self.current_intruder = None
        self.conversation_thread = None
        
        # Face recognition state
        self.face_db = self.load_face_database()
        self.last_action_time = 0
        self.recognition_buffer = deque(maxlen=SMOOTH_WINDOW)
        self.last_speech_time = time.time()
        
        # Video capture
        self.cap = None
        self.video_thread = None
        self.video_running = False
        
        # PERFORMANCE: Frame counter for skipping
        self.frame_counter = 0
        
        # Conversation timeout thread
        self.timeout_thread = None
        self.timeout_active = False
        
        print("\n✅ All components initialized!\n")
    
    def load_face_database(self):
        """Load enrolled faces from disk"""
        if os.path.exists(EMB_FILE):
            with open(EMB_FILE, "rb") as f:
                raw = pickle.load(f)
            db = {name: [np.array(e) for e in arr] for name, arr in raw.items()}
            print(f"📂 Loaded {len(db)} enrolled person(s): {list(db.keys())}")
            return db
        print("📂 No enrolled faces found. Use 'Enroll' to add trusted persons.")
        return {}
    
    def reload_face_database(self):
        """Reload face database (after enrollment)"""
        self.face_db = self.load_face_database()
    
    def start(self):
        """Start the guard system"""
        print("\n" + "="*70)
        print("🎤 VOICE CONTROL ACTIVE - Listening for commands...")
        print("="*70)
        
        # Start speech recognition
        self.speech.start_listening()
        
        try:
            # Main loop
            while True:
                # Check if speech recognizer needs restart
                if self.speech.needs_restart:
                    self.speech.restart_listener()
                
                time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n\n🛑 Shutting down...")
            self.shutdown()
    
    def shutdown(self):
        """Shutdown the system gracefully"""
        print("Stopping all components...")
        
        # Stop timeout monitoring
        self.timeout_active = False
        
        # Stop video
        self.stop_video_monitoring()
        
        # Stop speech recognition
        self.speech.stop_listening_func()
        
        # Quit TTS
        self.tts.quit()
        
        print("✅ Shutdown complete")
        sys.exit(0)
    
    # ==================== VOICE COMMAND HANDLERS ====================
    
    def handle_voice_command(self, command, text):
        """Handle voice commands - returns True/False for success"""
        print(f"\n{'='*70}")
        print(f"🎙️  COMMAND: {command.upper()}")
        print(f"{'='*70}\n")
        
        if command == 'guard_on':
            return self.activate_guard_mode()
        
        elif command == 'guard_off':
            return self.deactivate_guard_mode()
        
        elif command == 'enroll':
            return self.start_enrollment()
        
        return False
    
    def activate_guard_mode(self):
        """Activate guard mode - start monitoring"""
        if self.guard_active:
            msg = "Guard mode is already active"
            print(f"ℹ️  {msg}")
            self.tts.speak(msg, mode=VoiceMode.NORMAL)
            return True
        
        if not self.face_db:
            msg = "Cannot activate guard mode. No trusted persons enrolled. Please enroll first."
            print(f"❌ {msg}")
            self.tts.speak(msg, mode=VoiceMode.ALERT)
            return False
        
        self.guard_active = True
        msg = f"Guard mode activated. Monitoring room for {len(self.face_db)} trusted person(s)."
        print(f"\n🛡️  {msg}")
        self.tts.speak(msg, mode=VoiceMode.NORMAL)
        
        # Start video monitoring in separate thread
        self.start_video_monitoring()
        return True
    
    def deactivate_guard_mode(self):
        """Deactivate guard mode"""
        if not self.guard_active:
            msg = "Guard mode is not active"
            print(f"ℹ️  {msg}")
            self.tts.speak(msg, mode=VoiceMode.NORMAL)
            return True
        
        self.guard_active = False
        self.in_trusted_conversation = False
        self.in_conversation = False
        self.timeout_active = False
        
        msg = "Guard mode deactivated. Monitoring stopped."
        print(f"\n🔓 {msg}")
        self.tts.speak(msg, mode=VoiceMode.NORMAL)
        
        # Stop video monitoring
        self.stop_video_monitoring()
        return True
    
    def start_enrollment(self):
        """Start enrollment process"""
        if self.guard_active:
            msg = "Cannot enroll while guard mode is active. Say 'Guard Mode Off' first."
            print(f"⚠️  {msg}")
            self.tts.speak(msg, mode=VoiceMode.ALERT)
            return False
        
        self.enrolling = True
        self.enrollment.start_enrollment()
        return True
    
    def handle_enrollment_name(self, name):
        """Handle name capture during enrollment"""
        if not self.enrolling or not self.enrollment.is_active():
            return
        
        # Set the name and start photo capture
        self.enrollment.set_person_name(name)
        
        # Capture photos
        photos = self.enrollment.capture_photos_from_webcam()
        
        # Process enrollment
        if photos:
            success = self.enrollment.process_enrollment(photos)
            if success:
                # Reload face database
                self.reload_face_database()
        
        # Reset enrollment state
        self.enrolling = False
        self.enrollment.reset()
    
    # ==================== VIDEO MONITORING (OPTIMIZED) ====================
    
    def start_video_monitoring(self):
        """Start video monitoring thread"""
        if self.video_running:
            return
        
        self.video_running = True
        self.frame_counter = 0
        self.video_thread = threading.Thread(target=self.video_monitoring_loop, daemon=True)
        self.video_thread.start()
        print("📹 Video monitoring started (optimized mode)")
    
    def stop_video_monitoring(self):
        """Stop video monitoring"""
        self.video_running = False
        if self.video_thread:
            self.video_thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
        print("📹 Video monitoring stopped")
    
    def video_monitoring_loop(self):
        """Main video monitoring loop - OPTIMIZED"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("❌ Cannot open webcam")
            self.guard_active = False
            return
        
        # OPTIMIZATION: Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("📹 Webcam opened successfully (640x480 @ 30fps)")
        print(f"⚡ Performance mode: Processing every {FRAME_SKIP} frames at {DETECTION_SCALE*100}% scale")
        
        last_faces = []
        
        while self.video_running and self.guard_active:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            
            self.frame_counter += 1
            
            # KEY FIX: Skip face processing if in trusted conversation
            if not self.in_trusted_conversation:
                # Only process every Nth frame
                if self.frame_counter % FRAME_SKIP == 0:
                    detected_faces = self.process_frame(frame)
                    if detected_faces:
                        last_faces = detected_faces
            else:
                # During conversation, just show "IN CONVERSATION" status
                last_faces = []
            
            # Display frame
            display_frame = self.draw_display_frame(frame, last_faces)
            
            if DISPLAY_SCALE != 1.0:
                display_width = int(frame.shape[1] * DISPLAY_SCALE)
                display_height = int(frame.shape[0] * DISPLAY_SCALE)
                display_frame = cv2.resize(display_frame, (display_width, display_height))
            
            cv2.imshow("AI Room Guard - Press 'q' to exit", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
    
    def draw_display_frame(self, frame, faces):
        """Draw visualization on frame"""
        display = frame.copy()
        
        # Status text
        if self.in_trusted_conversation:
            status = "IN CONVERSATION - Monitoring Paused"
            color = (0, 200, 255)  # Orange
        elif self.guard_active:
            status = "GUARD MODE: ACTIVE"
            color = (0, 255, 0)  # Green
        else:
            status = "GUARD MODE: OFF"
            color = (0, 0, 255)  # Red
        
        cv2.putText(display, status, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Draw faces (only when not in conversation)
        if not self.in_trusted_conversation:
            for face_info in faces:
                top, right, bottom, left = face_info['location']
                name = face_info['name']
                distance = face_info['distance']
                
                # Scale back to original frame size
                scale_factor = 1.0 / DETECTION_SCALE
                top = int(top * scale_factor)
                right = int(right * scale_factor)
                bottom = int(bottom * scale_factor)
                left = int(left * scale_factor)
                
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(display, (left, top), (right, bottom), color, 2)
                
                label = f"{name} ({distance:.2f})" if name != "Unknown" else f"Unknown ({distance:.2f})"
                cv2.putText(display, label, (left, top - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # FPS counter
        fps_text = f"Processing: Every {FRAME_SKIP} frames"
        cv2.putText(display, fps_text, (10, display.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return display
    
    def process_frame(self, frame):
        """Process video frame for face recognition - OPTIMIZED"""
        # Resize for detection
        small = cv2.resize(frame, (0, 0), fx=DETECTION_SCALE, fy=DETECTION_SCALE)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        face_locations = face_recognition.face_locations(rgb, model='hog')
        
        if not face_locations:
            return []
        
        face_encodings = face_recognition.face_encodings(rgb, face_locations)
        
        detected_faces = []
        
        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
            name, distance = self.match_face(encoding)
            
            detected_faces.append({
                'location': (top, right, bottom, left),
                'name': name,
                'distance': distance,
                'encoding': encoding
            })
            
            # Add to buffer for smoothing
            self.recognition_buffer.append(name)
            
            # Get majority vote
            if len(self.recognition_buffer) >= SMOOTH_WINDOW:
                recognized = self.majority_vote(self.recognition_buffer)
                
                # Check cooldown
                current_time = time.time()
                if current_time - self.last_action_time < ACTION_COOLDOWN:
                    continue
                
                # Handle recognition result
                if recognized != "Unknown":
                    self.handle_trusted_person(recognized, frame)
                else:
                    self.handle_unknown_person(frame)
                
                self.last_action_time = current_time
        
        return detected_faces
    
    def match_face(self, encoding):
        """Match face encoding against database"""
        if not self.face_db:
            return "Unknown", 999.0
        
        best_name = None
        best_distance = float('inf')
        
        for name, embeddings in self.face_db.items():
            for emb in embeddings:
                distance = np.linalg.norm(encoding - emb)
                if distance < best_distance:
                    best_distance = distance
                    best_name = name
        
        if best_distance < RECOGNITION_THRESHOLD:
            return best_name, best_distance
        else:
            return "Unknown", best_distance
    
    def majority_vote(self, buffer):
        """Get majority vote from recognition buffer"""
        if not buffer:
            return None
        counts = {}
        for name in buffer:
            counts[name] = counts.get(name, 0) + 1
        return max(counts, key=counts.get)
    
    # ==================== PERSON HANDLERS ====================
    
    def handle_trusted_person(self, name, frame):
        """Handle recognized trusted person"""
        print(f"\n{'='*70}")
        print(f"✅ TRUSTED PERSON DETECTED: {name}")
        print(f"{'='*70}\n")
        
        # Save snapshot
        self.save_snapshot(frame, name)
        
        # Welcome message
        welcome_msg = f"Welcome back, {name}! Room access granted."
        print(f"🎉 {welcome_msg}")
        self.tts.speak(welcome_msg, mode=VoiceMode.FRIENDLY)
        
        # CRITICAL FIX: Enter conversation mode and PAUSE monitoring
        self.in_trusted_conversation = True
        self.last_speech_time = time.time()
        
        # Reset trusted conversation history for new conversation
        if self.llm_agent:
            self.llm_agent.trusted_conversation_history = []
        
        # Switch to conversation mode
        self.speech.state = SystemState.TRUSTED_CONVERSATION
        self.speech.configure_for_mode()
        self.speech.needs_restart = True
        
        print(f"💬 Conversation mode active. Face monitoring PAUSED.")
        print(f"   Say something to chat, or 'bye' to end conversation.")
        print(f"   Auto-timeout after {CONVERSATION_TIMEOUT}s of silence.\n")
        
        # Start conversation timeout monitor
        self.start_conversation_timeout()
    
    def handle_unknown_person(self, frame):
        """Handle unrecognized person - start escalation"""
        if self.in_conversation or self.in_trusted_conversation:
            return  # Don't interrupt ongoing conversation
        
        print(f"\n{'='*70}")
        print(f"⚠️  UNKNOWN PERSON DETECTED")
        print(f"{'='*70}\n")
        
        # Save snapshot
        self.save_snapshot(frame, "unknown")
        
        # Start conversation with intruder
        self.in_conversation = True
        self.current_intruder = "unknown"
        
        # Initialize LLM conversation
        if self.llm_agent:
            initial_message = self.llm_agent.start_interaction()
            print(f"🤖 [Guard]: {initial_message}")
            self.tts.speak(initial_message, mode=VoiceMode.NORMAL)
        else:
            fallback_msg = "Excuse me, I don't recognize you. Who are you and why are you here?"
            print(f"🤖 [Guard]: {fallback_msg}")
            self.tts.speak(fallback_msg, mode=VoiceMode.ALERT)
        
        # Set up speech recognition for intruder responses
        self.speech.state = SystemState.GUARD_MODE
        self.speech.configure_for_mode()
        self.speech.needs_restart = True
    
    def handle_intruder_speech(self, intruder_text):
        """Handle speech from intruder during guard mode"""
        if not self.in_conversation:
            return
        
        print(f"\n👤 [Intruder]: {intruder_text}")
        
        # Process with LLM (UPDATED: now returns 4-tuple with permission_granted)
        if self.llm_agent:
            response, should_continue, alarm, permission_granted = self.llm_agent.process_intruder_response(intruder_text)
            
            if alarm:
                self.trigger_alarm()
                self.in_conversation = False
                self.llm_agent.reset()
            elif permission_granted:
                # Permission granted - person accepted
                print(f"\n{'='*70}")
                print(f"✅ PERMISSION GRANTED - Person accepted as legitimate")
                print(f"   Context: {self.llm_agent.conversation_context}")
                print(f"{'='*70}\n")
                
                self.in_conversation = False
                self.llm_agent.reset()
        else:
            response = "I need you to identify yourself and leave this room immediately."
            print(f"🤖 [Guard]: {response}")
            self.tts.speak(response, mode=VoiceMode.ALERT)
    
    def handle_trusted_speech(self, trusted_text):
        """Handle conversation with trusted person"""
        # Update last speech time (reset timeout)
        self.last_speech_time = time.time()
        
        print(f"\n💬 [Trusted Person]: {trusted_text}")
        
        # Check for goodbye phrases
        goodbye_phrases = ['bye', 'goodbye', 'see you', 'later', 'thank you', 
                          'thanks', 'that\'s all', 'done', 'end conversation']
        
        if any(phrase in trusted_text.lower() for phrase in goodbye_phrases):
            response = "Goodbye! Resuming room monitoring."
            print(f"🤖 [Guard]: {response}")
            self.tts.speak(response, mode=VoiceMode.FRIENDLY)
            
            # End conversation and resume monitoring
            self.end_trusted_conversation()
            return
        
        # Generate conversational response with LLM
        response = self.generate_friendly_response(trusted_text)
        print(f"🤖 [Guard]: {response}")
        self.tts.speak(response, mode=VoiceMode.FRIENDLY)
    
    def generate_friendly_response(self, user_text):
        """Generate a friendly conversational response using LLM with context"""
        if self.llm_agent and self.llm_agent.llm_available:
            try:
                # Build conversation history context
                history_context = ""
                if self.llm_agent.trusted_conversation_history:
                    history_context = "\n\nConversation history:\n"
                    for user_msg, agent_msg in self.llm_agent.trusted_conversation_history[-5:]:  # Last 5 exchanges
                        history_context += f"User: {user_msg}\nGuard: {agent_msg}\n"
                
                # Enhanced prompt with conversation history
                prompt = f"""You are a friendly and helpful AI room guard assistant. You're having a casual conversation with a trusted person in their room.

Guidelines:
- Be warm, helpful, and conversational
- Answer questions directly and accurately
- Keep responses brief (1-2 sentences, under 25 words)
- If asked for calculations, provide the answer
- If asked about time/date, mention you don't have real-time access but be friendly
- If asked general knowledge, answer helpfully
- Maintain a friendly, personable tone
- IMPORTANT: Use the conversation history to provide contextual responses{history_context}

Current user message: "{user_text}"

Your response:"""
                
                result = self.llm_agent.model.generate_content(prompt)
                response = result.text.strip()
                
                # Remove any quotes that LLM might add
                response = response.strip('"').strip("'")
                
                # Add to conversation history
                self.llm_agent.trusted_conversation_history.append((user_text, response))
                
                return response
                
            except Exception as e:
                print(f"[LLM Error]: {e}")
                import traceback
                traceback.print_exc()
                
                # Fallback responses based on keywords
                text_lower = user_text.lower()
                
                # Check for continuation words (context-dependent)
                if any(word in text_lower for word in ['more', 'another', 'some', 'continue', 'next', 'tell me more']):
                    if self.llm_agent.trusted_conversation_history:
                        return "Sure! Let me know specifically what you'd like to know more about from our chat."
                    return "More of what? Let me know what you're interested in!"
                
                # Math questions
                if any(word in text_lower for word in ['plus', '+', 'add', 'minus', '-', 'multiply', 'times', 'divide']):
                    try:
                        # Try to extract and solve simple math
                        import re
                        numbers = re.findall(r'\d+', user_text)
                        if len(numbers) >= 2:
                            a, b = int(numbers[0]), int(numbers[1])
                            if 'plus' in text_lower or '+' in user_text:
                                return f"{a} plus {b} equals {a + b}!"
                            elif 'minus' in text_lower or '-' in user_text:
                                return f"{a} minus {b} equals {a - b}!"
                            elif 'times' in text_lower or 'multiply' in text_lower or '*' in user_text:
                                return f"{a} times {b} equals {a * b}!"
                            elif 'divide' in text_lower or '/' in user_text:
                                return f"{a} divided by {b} equals {a / b}!"
                    except:
                        pass
                    return "I can help with that calculation!"
                
                # Time questions
                elif any(word in text_lower for word in ['time', 'clock', 'hour']):
                    return "I don't have access to the current time, but I'm here to help with other things!"
                
                # Weather questions
                elif 'weather' in text_lower:
                    return "I can't check the weather, but I hope it's nice outside!"
                
                # How are you / greetings
                elif any(word in text_lower for word in ['how are you', 'how are u', 'whats up', "what's up"]):
                    return "I'm doing great! Just keeping your room safe. How can I help you?"
                
                # Generic helpful response
                return "I'm here to help! What would you like to know?"
        
        else:
            # No LLM available - use basic responses with history awareness
            text_lower = user_text.lower()
            
            # Check for continuation requests
            if any(word in text_lower for word in ['more', 'another', 'some', 'continue']):
                return "I'd love to help! Can you be more specific about what you'd like to know more about?"
            
            if any(word in text_lower for word in ['plus', '+', 'add']):
                return "I can help with math! Unfortunately, I need my AI brain active for calculations."
            elif any(word in text_lower for word in ['how are you', 'whats up']):
                return "I'm doing great! Just keeping your room safe."
            else:
                return "I'm here keeping your room safe! Feel free to chat."
    
    def start_conversation_timeout(self):
        """Start monitoring for conversation timeout"""
        self.timeout_active = True
        self.timeout_thread = threading.Thread(target=self.conversation_timeout_monitor, daemon=True)
        self.timeout_thread.start()
    
    def conversation_timeout_monitor(self):
        """Monitor for conversation timeout"""
        print(f"[Timeout Monitor] Started - {CONVERSATION_TIMEOUT}s timeout")
        
        while self.timeout_active and self.in_trusted_conversation:
            time.sleep(1)
            
            # Check if enough silence time has passed
            silence_duration = time.time() - self.last_speech_time
            
            if silence_duration >= CONVERSATION_TIMEOUT:
                print(f"\n[Timeout Monitor] {CONVERSATION_TIMEOUT}s of silence detected")
                print("[Timeout Monitor] Ending conversation and resuming monitoring\n")
                
                # End conversation
                self.end_trusted_conversation()
                
                # Optionally announce timeout
                msg = "Conversation timed out. Resuming room monitoring."
                self.tts.speak(msg, mode=VoiceMode.NORMAL)
                break
        
        print("[Timeout Monitor] Stopped")
    
    def end_trusted_conversation(self):
        """End trusted conversation and resume monitoring"""
        print(f"\n{'='*70}")
        print("💬 ENDING CONVERSATION - Resuming monitoring")
        print(f"{'='*70}\n")
        
        self.in_trusted_conversation = False
        self.timeout_active = False
        
        # Return to guard mode
        self.speech.state = SystemState.GUARD_MODE
        self.speech.configure_for_mode()
        self.speech.needs_restart = True
        
        # Clear recognition buffer to avoid immediate re-detection
        self.recognition_buffer.clear()
        self.last_action_time = time.time()
        
        print("✅ Face monitoring RESUMED")
    
    def trigger_alarm(self):
        """Trigger alarm for intruder"""
        print(f"\n{'🚨'*35}")
        print("🚨 ALARM TRIGGERED - INTRUDER REFUSED TO COOPERATE                🚨")
        print(f"{'🚨'*35}\n")
        
        alarm_msg = "ALARM! ALARM! Security breach detected! Authorities have been notified! Leave immediately!"
        print(f"🚨 {alarm_msg}")
        self.tts.speak(alarm_msg, mode=VoiceMode.ALERT)
        
        self.log_event("ALARM_TRIGGERED - Intruder refused to cooperate")
    
    def save_snapshot(self, frame, label):
        """Save snapshot of detected person"""
        os.makedirs(SNAP_DIR, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(SNAP_DIR, f"{label}_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        print(f"📸 Snapshot saved: {filename}")
        self.log_event(f"SNAPSHOT {label} -> {filename}")
        return filename
    
    def log_event(self, message):
        """Log events to file"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_file = "events.log"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{timestamp} | {message}\n")


# ==================== MAIN ENTRY POINT ====================

def main():
    """Main entry point"""
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║              🛡️  AI ROOM GUARD SYSTEM - EE782 🛡️                   ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    guard = AIRoomGuard()
    guard.start()

if __name__ == "__main__":
    main()
