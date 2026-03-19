"""
interactive_guard_chat.py

Interactive terminal-based chat to test the conversational guard agent.
You play the role of an intruder, and the agent responds.
"""

import os
import sys

# Check for API key
api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    print("WARNING: GEMINI_API_KEY not set. Using rule-based responses.")
    print("For LLM responses, set: export GEMINI_API_KEY='your-key-here'\n")

# Import Gemini if available
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    print("WARNING: google-generativeai not installed. Using rule-based responses.")
    print("Install with: pip install google-generativeai\n")
    GEMINI_AVAILABLE = False

class EscalationLevel:
    NONE = 0
    LEVEL_1_INQUIRY = 1
    LEVEL_2_SUSPICION = 2
    LEVEL_3_WARNING = 3
    LEVEL_4_ALERT = 4
    
    NAMES = {
        0: "NONE",
        1: "LEVEL_1_INQUIRY",
        2: "LEVEL_2_SUSPICION",
        3: "LEVEL_3_WARNING",
        4: "LEVEL_4_ALERT"
    }

class InteractiveGuardAgent:
    def __init__(self, api_key=None):
        self.escalation_level = EscalationLevel.NONE
        self.conversation_history = []
        self.llm_available = False
        
        # Initialize Gemini if available
        if GEMINI_AVAILABLE and api_key:
            try:
                genai.configure(api_key=api_key)
                models = ['gemini-2.5-flash', 'gemini-1.5-pro', 'gemini-pro']
                
                for model_name in models:
                    try:
                        self.model = genai.GenerativeModel(model_name)
                        test = self.model.generate_content("test")
                        if test and test.text:
                            self.llm_available = True
                            print(f"✓ Using Gemini model: {model_name}\n")
                            break
                    except:
                        continue
                        
                if not self.llm_available:
                    print("! Could not initialize Gemini. Using rule-based system.\n")
            except Exception as e:
                print(f"! Gemini initialization failed: {e}")
                print("! Using rule-based system.\n")
        else:
            print("! Using rule-based system (no LLM).\n")
    
    def start_conversation(self):
        """Start the conversation"""
        self.escalation_level = EscalationLevel.LEVEL_1_INQUIRY
        greeting = "Hello, I don't recognize you. Who are you and what brings you here?"
        self.conversation_history.append(("AGENT", greeting))
        return greeting
    
    def analyze_and_respond(self, intruder_speech):
        """Analyze intruder response and generate next message"""
        self.conversation_history.append(("INTRUDER", intruder_speech))
        
        if self.llm_available:
            return self._llm_respond(intruder_speech)
        else:
            return self._rule_based_respond(intruder_speech)
    
    def _llm_respond(self, intruder_speech):
        """Use LLM to analyze and respond"""
        history_text = "\n".join([f"{role}: {text}" for role, text in self.conversation_history])
        
        prompt = f"""You are an AI security guard for a hostel room. An unrecognized person is at the door.

Current escalation level: {EscalationLevel.NAMES[self.escalation_level]}

Conversation so far:
{history_text}

Analyze the intruder's last response: "{intruder_speech}"

Based on their response, decide:
1. ESCALATION_DECISION: Should we escalate (go to next level), maintain (stay at current level), or accept (they seem legitimate)?
   - Clear, reasonable explanation → ACCEPT or MAINTAIN
   - Vague, evasive, or suspicious → ESCALATE
   - Refuse to answer or hostile → ESCALATE
   - Claim to know room owner but no specifics → MAINTAIN (ask follow-up)
   - Multiple evasions → ESCALATE

2. NEXT_RESPONSE: Generate a natural spoken response (1-2 sentences) that:
   - At LEVEL_1_INQUIRY: Be polite and curious, ask for details
   - At LEVEL_2_SUSPICION: Be firm, express doubt, ask specific questions
   - At LEVEL_3_WARNING: Be stern, give clear warning to leave
   - At LEVEL_4_ALERT: Announce security alert

Format your response EXACTLY as:
ESCALATION_DECISION: [ACCEPT/MAINTAIN/ESCALATE]
NEXT_RESPONSE: [your spoken response here]

Be conversational and natural. Reference what they said."""

        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Parse response
            lines = response_text.split('\n')
            decision = None
            next_response = None
            
            for line in lines:
                if 'ESCALATION_DECISION:' in line:
                    decision = line.split(':', 1)[1].strip().upper()
                elif 'NEXT_RESPONSE:' in line:
                    next_response = line.split(':', 1)[1].strip()
            
            # Apply decision
            if decision == 'ESCALATE':
                self._escalate()
                status = f"[ESCALATED to {EscalationLevel.NAMES[self.escalation_level]}]"
            elif decision == 'ACCEPT':
                status = "[ACCEPTED - Person seems legitimate]"
                if next_response:
                    self.conversation_history.append(("AGENT", next_response))
                    return next_response, True, status
            else:  # MAINTAIN
                status = f"[MAINTAINED at {EscalationLevel.NAMES[self.escalation_level]}]"
            
            if next_response:
                self.conversation_history.append(("AGENT", next_response))
                return next_response, False, status
            else:
                return self._get_fallback_response(), False, status
                
        except Exception as e:
            print(f"\n[LLM Error: {e}]")
            return self._rule_based_respond(intruder_speech)
    
    def _rule_based_respond(self, intruder_speech):
        """Fallback rule-based system"""
        speech_lower = intruder_speech.lower()
        
        # Simple keyword analysis
        good_keywords = ['friend', 'invited', 'roommate', 'expected', 'name is']
        bad_keywords = ['none', 'nothing', "don't", 'why', 'leave']
        
        if any(word in speech_lower for word in bad_keywords) or len(intruder_speech.strip()) < 10:
            self._escalate()
            status = f"[ESCALATED to {EscalationLevel.NAMES[self.escalation_level]}]"
        elif any(word in speech_lower for word in good_keywords):
            status = f"[MAINTAINED at {EscalationLevel.NAMES[self.escalation_level]}]"
        else:
            status = f"[MAINTAINED at {EscalationLevel.NAMES[self.escalation_level]}]"
        
        response = self._get_fallback_response()
        self.conversation_history.append(("AGENT", response))
        return response, False, status
    
    def _escalate(self):
        """Move to next level"""
        if self.escalation_level < EscalationLevel.LEVEL_4_ALERT:
            self.escalation_level += 1
    
    def _get_fallback_response(self):
        """Get scripted response for current level"""
        responses = {
            EscalationLevel.LEVEL_1_INQUIRY: "Please tell me clearly who you are and why you're here.",
            EscalationLevel.LEVEL_2_SUSPICION: "I'm not satisfied with your answer. This room is monitored. State your business clearly.",
            EscalationLevel.LEVEL_3_WARNING: "This is your final warning. Leave immediately or I will alert security.",
            EscalationLevel.LEVEL_4_ALERT: "Security alert! Intruder detected! Authorities are being notified!"
        }
        return responses.get(self.escalation_level, "Please identify yourself.")


def main():
    """Main interactive chat loop"""
    print("="*70)
    print("         AI GUARD AGENT - INTERACTIVE CONVERSATION TEST")
    print("="*70)
    print("\nYou are playing the role of an unknown person at the door.")
    print("The AI guard will question you. Type your responses.")
    print("Type 'quit' or 'exit' to end the conversation.\n")
    
    agent = InteractiveGuardAgent(api_key=api_key)
    
    # Start conversation
    print("-"*70)
    greeting = agent.start_conversation()
    print(f"\n🤖 GUARD: {greeting}\n")
    
    conversation_count = 0
    
    while True:
        # Get user input
        try:
            user_input = input("👤 YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nConversation ended.")
            break
        
        if not user_input:
            print("   (Please say something)\n")
            continue
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nConversation ended.")
            break
        
        conversation_count += 1
        
        # Get agent response
        response, accepted, status = agent.analyze_and_respond(user_input)
        
        print(f"\n   {status}")
        print(f"\n🤖 GUARD: {response}\n")
        
        if accepted:
            print("-"*70)
            print("✓ CONVERSATION ENDED: Person accepted as legitimate")
            print("-"*70)
            break
        
        if agent.escalation_level == EscalationLevel.LEVEL_4_ALERT:
            print("-"*70)
            print("⚠ MAXIMUM ALERT LEVEL REACHED")
            print("-"*70)
            break
        
        if conversation_count >= 10:
            print("\n(Maximum conversation length reached)")
            break
    
    # Summary
    print("\n" + "="*70)
    print("CONVERSATION SUMMARY")
    print("="*70)
    print(f"Total exchanges: {conversation_count}")
    print(f"Final escalation level: {EscalationLevel.NAMES[agent.escalation_level]}")
    print(f"\nFull conversation history:")
    print("-"*70)
    for i, (role, text) in enumerate(agent.conversation_history, 1):
        print(f"{i}. {role}: {text}")
    print("="*70)


if __name__ == "__main__":
    main()