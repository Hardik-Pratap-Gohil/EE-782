"""
LLMConversationAgent.py - ENHANCED VERSION

Key improvements:
1. Proper context maintenance using conversation history
2. Sophisticated permission granting logic
3. Detailed event logging for each conversation
4. Better escalation decisions based on accumulated context
"""

import os
import time
import json
from enum import Enum
from datetime import datetime

# Gemini integration
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("[ERROR] google-generativeai not installed. Run: pip install google-generativeai")


class EscalationLevel(Enum):
    """Escalation levels for intruder interaction"""
    LEVEL_1_INQUIRY = 1      # Polite inquiry
    LEVEL_2_SUSPICION = 2    # Firm questioning with suspicion
    LEVEL_3_WARNING = 3      # Direct warning
    LEVEL_4_ALERT = 4        # Final threat/alarm


class ConversationLogger:
    """Handles detailed logging of conversations"""
    
    def __init__(self, log_dir="conversation_logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.current_conversation = None
        self.conversation_start = None
    
    def start_conversation(self, person_type="unknown"):
        """Start a new conversation log"""
        self.conversation_start = datetime.now()
        timestamp = self.conversation_start.strftime("%Y%m%d_%H%M%S")
        
        self.current_conversation = {
            "start_time": self.conversation_start.isoformat(),
            "person_type": person_type,
            "conversation_id": f"{person_type}_{timestamp}",
            "exchanges": [],
            "escalations": [],
            "outcome": "ongoing",
            "metadata": {}
        }
        
        print(f"[Logger] Started conversation log: {self.current_conversation['conversation_id']}")
    
    def log_exchange(self, speaker, message, metadata=None):
        """Log a single exchange"""
        if not self.current_conversation:
            return
        
        exchange = {
            "timestamp": datetime.now().isoformat(),
            "speaker": speaker,
            "message": message,
            "metadata": metadata or {}
        }
        
        self.current_conversation["exchanges"].append(exchange)
    
    def log_escalation(self, from_level, to_level, reason):
        """Log an escalation event"""
        if not self.current_conversation:
            return
        
        escalation = {
            "timestamp": datetime.now().isoformat(),
            "from": from_level.name,
            "to": to_level.name,
            "reason": reason
        }
        
        self.current_conversation["escalations"].append(escalation)
        print(f"[Logger] Escalation: {from_level.name} → {to_level.name} ({reason})")
    
    def log_decision(self, decision, reason):
        """Log an AI decision"""
        if not self.current_conversation:
            return
        
        self.current_conversation["metadata"]["last_decision"] = {
            "timestamp": datetime.now().isoformat(),
            "decision": decision,
            "reason": reason
        }
    
    def end_conversation(self, outcome, summary=None):
        """End conversation and save log"""
        if not self.current_conversation:
            return
        
        end_time = datetime.now()
        duration = (end_time - self.conversation_start).total_seconds()
        
        self.current_conversation["end_time"] = end_time.isoformat()
        self.current_conversation["duration_seconds"] = duration
        self.current_conversation["outcome"] = outcome
        self.current_conversation["total_exchanges"] = len(self.current_conversation["exchanges"])
        
        if summary:
            self.current_conversation["summary"] = summary
        
        # Save to file
        filename = os.path.join(
            self.log_dir,
            f"{self.current_conversation['conversation_id']}.json"
        )
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(self.current_conversation, f, indent=2, ensure_ascii=False)
        
        print(f"[Logger] Conversation saved: {filename}")
        print(f"[Logger] Duration: {duration:.1f}s, Exchanges: {self.current_conversation['total_exchanges']}, Outcome: {outcome}")
        
        # Also append to master log
        self._append_to_master_log()
        
        self.current_conversation = None
    
    def _append_to_master_log(self):
        """Append summary to master log file"""
        master_log = os.path.join(self.log_dir, "master_log.txt")
        
        with open(master_log, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"Conversation: {self.current_conversation['conversation_id']}\n")
            f.write(f"Start: {self.current_conversation['start_time']}\n")
            f.write(f"Duration: {self.current_conversation['duration_seconds']:.1f}s\n")
            f.write(f"Outcome: {self.current_conversation['outcome']}\n")
            f.write(f"Exchanges: {self.current_conversation['total_exchanges']}\n")
            f.write(f"\nConversation:\n")
            
            for ex in self.current_conversation["exchanges"]:
                speaker = ex["speaker"]
                message = ex["message"]
                f.write(f"  [{speaker}]: {message}\n")
            
            if self.current_conversation.get("summary"):
                f.write(f"\nSummary: {self.current_conversation['summary']}\n")
            
            f.write(f"{'='*80}\n")


class LLMConversationAgent:
    """Manages conversations with intruders using Gemini LLM with proper context"""
    
    def __init__(self, api_key=None, tts=None, owner_name="the owner"):
        """
        Initialize the conversation agent.
        
        Args:
            api_key: Gemini API key
            tts: TextToSpeech instance
            owner_name: Name of the room owner (for context)
        """
        self.tts = tts
        self.model = None
        self.llm_available = False
        self.owner_name = owner_name
        
        # Conversation state
        self.escalation_level = EscalationLevel.LEVEL_1_INQUIRY
        self.conversation_history = []
        self.start_time = None
        self.response_count = 0
        self.evasion_count = 0
        self.hostile_count = 0
        self.permission_granted = False
        
        # Trusted conversation history
        self.trusted_conversation_history = []
        
        # Context for LLM (maintained across exchanges)
        self.conversation_context = {
            "claimed_identity": None,
            "claimed_purpose": None,
            "relationship_to_owner": None,
            "specific_details_provided": [],
            "red_flags": [],
            "positive_indicators": []
        }
        
        # Logger
        self.logger = ConversationLogger()
        
        # Initialize Gemini
        self._initialize_gemini(api_key)
        
        print(f"[LLM] Conversation agent initialized")
    
    def _initialize_gemini(self, api_key):
        """Initialize Gemini model"""
        if not GEMINI_AVAILABLE:
            print("[LLM] WARNING: Using fallback rule-based responses (Gemini not available)")
            return
        
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            print("[LLM] WARNING: GEMINI_API_KEY not found. Using fallback responses.")
            return
        
        try:
            genai.configure(api_key=key)
            
            models_to_try = [
                'gemini-2.0-flash-exp',
                'gemini-2.5-flash',
                'gemini-2.5-pro',
                'gemini-pro'
            ]
            
            for model_name in models_to_try:
                try:
                    self.model = genai.GenerativeModel(model_name)
                    test = self.model.generate_content("Hello")
                    if test and test.text:
                        self.llm_available = True
                        print(f"[LLM] ✓ Using Gemini model: {model_name}")
                        return
                except Exception:
                    continue
            
            print("[LLM] WARNING: Could not initialize any Gemini model. Using fallbacks.")
            
        except Exception as e:
            print(f"[LLM] ERROR: Gemini initialization failed: {e}")
    
    def start_interaction(self):
        """Start a new interaction with an intruder"""
        self.escalation_level = EscalationLevel.LEVEL_1_INQUIRY
        self.conversation_history = []
        self.start_time = time.time()
        self.response_count = 0
        self.evasion_count = 0
        self.hostile_count = 0
        self.permission_granted = False
        
        # Reset context
        self.conversation_context = {
            "claimed_identity": None,
            "claimed_purpose": None,
            "relationship_to_owner": None,
            "specific_details_provided": [],
            "red_flags": [],
            "positive_indicators": []
        }
        
        # Start logging
        self.logger.start_conversation("intruder")
        
        print(f"\n{'='*70}")
        print("[INTRUDER DETECTED] Starting conversation")
        print(f"{'='*70}\n")
        
        # Generate initial greeting
        initial_message = self._generate_initial_greeting()
        self.conversation_history.append(("AGENT", initial_message))
        self.logger.log_exchange("AGENT", initial_message)
        
        return initial_message
    
    def process_intruder_response(self, intruder_text):
        """
        Process intruder's response with full context awareness.
        
        Returns:
            tuple: (agent_response, should_continue, should_alarm, permission_granted)
        """
        if not intruder_text or len(intruder_text.strip()) == 0:
            return None, True, False, False
        
        print(f"\n[Intruder]: {intruder_text}")
        
        # Add to history
        self.conversation_history.append(("INTRUDER", intruder_text))
        self.logger.log_exchange("INTRUDER", intruder_text)
        self.response_count += 1
        
        # Generate response using LLM with full context
        if self.llm_available:
            agent_response, decision = self._llm_respond_with_context(intruder_text)
        else:
            agent_response, decision = self._rule_based_respond(intruder_text)
        
        # Add agent response to history
        self.conversation_history.append(("AGENT", agent_response))
        self.logger.log_exchange("AGENT", agent_response, {"decision": decision})
        
        # Speak the response
        if self.tts and agent_response:
            from TexttoSpeech import VoiceMode
            mode = self._get_voice_mode()
            self.tts.speak(agent_response, mode=mode)
        
        print(f"[Guard]: {agent_response}")
        print(f"[Status] Level: {self.escalation_level.name}, Decision: {decision}")
        
        # Check outcomes
        should_alarm = self.escalation_level == EscalationLevel.LEVEL_4_ALERT
        should_continue = not (decision == 'ACCEPT' or should_alarm)
        
        if decision == 'ACCEPT':
            self.permission_granted = True
            self.logger.end_conversation("ACCEPTED", f"Person granted access: {self.conversation_context.get('claimed_identity', 'Unknown')}")
        elif should_alarm:
            self.logger.end_conversation("ALARM", "Maximum escalation reached")
        
        return agent_response, should_continue, should_alarm, self.permission_granted
    
    def _generate_initial_greeting(self):
        """Generate the initial greeting"""
        greetings = [
            f"Hello! I'm {self.owner_name}'s AI assistant. I don't recognize you. Who are you and what brings you here?",
            f"Excuse me, I haven't seen you before. I'm monitoring this room for {self.owner_name}. May I know your name and why you're here?",
            f"Hi there. I don't believe we've met. Can you tell me who you are and your purpose for being here?",
        ]
        import random
        return random.choice(greetings)
    
    def _llm_respond_with_context(self, intruder_text):
        """Use Gemini LLM with full conversation context"""
        
        # Build conversation history
        history_text = "\n".join([f"{role}: {text}" for role, text in self.conversation_history])
        
        # Build context summary
        context_summary = self._build_context_summary()
        
        # Create comprehensive prompt
        prompt = f"""You are an AI security guard protecting {self.owner_name}'s room. An unrecognized person is present.

CURRENT SITUATION:
- Escalation level: {self.escalation_level.name}
- Time elapsed: {int(time.time() - self.start_time)} seconds
- Exchange count: {self.response_count}

CONVERSATION CONTEXT (accumulated knowledge):
{context_summary}

FULL CONVERSATION HISTORY:
{history_text}

INTRUDER'S LATEST RESPONSE: "{intruder_text}"

YOUR TASK:
Analyze the intruder's response in the context of the ENTIRE conversation and accumulated knowledge.

DECISION CRITERIA:

ACCEPT (grant entry) if:
- Clear, verifiable relationship to {self.owner_name} with specific details
  Examples: "I'm Sarah, {self.owner_name}'s roommate", "I'm here to pick up the laptop {self.owner_name} told me about"
- Provided specific, checkable information (names, purposes, prior arrangements)
- Consistent story across multiple exchanges
- No red flags or contradictions
- Reasonable explanation for being here

MAINTAIN (stay at current level) if:
- Somewhat vague but not hostile ("I'm visiting", "I'm a friend")
- Providing some information but needs clarification
- No immediate red flags but insufficient detail

ESCALATE if ANY of:
- Evasive: "none of your business", refuses to answer, deflects
- Hostile: profanity, threats, dismissive attitude
- Contradictory: story changes or contradicts earlier statements
- Suspicious: claims relationship but can't provide details when asked
- Time pressure: multiple exchanges without clear identification
- Caught in lie: factual errors about supposed relationship

IMPORTANT PERMISSION GRANTING:
- Be reasonable but cautious
- If someone gives a legitimate-sounding explanation with specifics, consider accepting
- Examples of acceptable: "I'm picking up textbooks I left here", "I'm {owner}'s lab partner getting notes"
- Examples of not acceptable: "Just looking around", "Friend of a friend", vague non-answers

Generate a natural response (1-2 sentences) and make a decision.

FORMAT YOUR RESPONSE EXACTLY AS:
DECISION: [ACCEPT/MAINTAIN/ESCALATE]
REASON: [brief explanation of your reasoning]
CONTEXT_UPDATE: [any new info learned about: identity, purpose, relationship, or red flags]
RESPONSE: [your natural spoken response to the intruder]

Example:
DECISION: ACCEPT
REASON: Provided specific verifiable details about being roommate with consistent story
CONTEXT_UPDATE: Identity confirmed as roommate, purpose is retrieving laptop
RESPONSE: Okay, that makes sense. Welcome! {self.owner_name} mentioned you might stop by."""

        try:
            result = self.model.generate_content(prompt)
            response_text = result.text.strip()
            
            # Parse response
            decision = None
            reason = None
            context_update = None
            response_msg = None
            
            lines = response_text.split('\n')
            for line in lines:
                line_upper = line.upper()
                if 'DECISION:' in line_upper:
                    decision = line.split(':', 1)[1].strip().upper()
                elif 'REASON:' in line_upper:
                    reason = line.split(':', 1)[1].strip()
                elif 'CONTEXT_UPDATE:' in line_upper:
                    context_update = line.split(':', 1)[1].strip()
                elif 'RESPONSE:' in line_upper:
                    response_msg = line.split(':', 1)[1].strip().strip('"').strip("'")
            
            # Update conversation context
            if context_update:
                self._update_context(intruder_text, context_update)
            
            # Log decision
            if reason:
                self.logger.log_decision(decision, reason)
            
            # Apply escalation decision
            old_level = self.escalation_level
            
            if decision == 'ESCALATE':
                self._escalate()
                if old_level != self.escalation_level:
                    self.logger.log_escalation(old_level, self.escalation_level, reason or "Automated escalation")
                print(f"   ↑ ESCALATED to {self.escalation_level.name} - {reason}")
            elif decision == 'ACCEPT':
                print(f"   ✓ ACCEPTED - {reason}")
                return response_msg if response_msg else "Okay, welcome!", 'ACCEPT'
            else:  # MAINTAIN
                print(f"   → MAINTAINED at {self.escalation_level.name} - {reason}")
            
            return response_msg if response_msg else self._get_fallback_response(), decision
                
        except Exception as e:
            print(f"[LLM ERROR] {e}")
            import traceback
            traceback.print_exc()
            return self._rule_based_respond(intruder_text)
    
    def _build_context_summary(self):
        """Build a summary of accumulated conversation context"""
        lines = []
        
        if self.conversation_context["claimed_identity"]:
            lines.append(f"- Claimed identity: {self.conversation_context['claimed_identity']}")
        
        if self.conversation_context["claimed_purpose"]:
            lines.append(f"- Claimed purpose: {self.conversation_context['claimed_purpose']}")
        
        if self.conversation_context["relationship_to_owner"]:
            lines.append(f"- Relationship to owner: {self.conversation_context['relationship_to_owner']}")
        
        if self.conversation_context["specific_details_provided"]:
            lines.append(f"- Details provided: {', '.join(self.conversation_context['specific_details_provided'])}")
        
        if self.conversation_context["red_flags"]:
            lines.append(f"- Red flags: {', '.join(self.conversation_context['red_flags'])}")
        
        if self.conversation_context["positive_indicators"]:
            lines.append(f"- Positive indicators: {', '.join(self.conversation_context['positive_indicators'])}")
        
        return "\n".join(lines) if lines else "No context accumulated yet"
    
    def _update_context(self, intruder_text, context_update):
        """Update conversation context based on new information"""
        text_lower = intruder_text.lower()
        update_lower = context_update.lower()
        
        # Extract identity
        if "name" in update_lower or "identity" in update_lower:
            # Try to extract a name
            words = intruder_text.split()
            for i, word in enumerate(words):
                if word.lower() in ["i'm", "im", "name", "called"]:
                    if i + 1 < len(words):
                        potential_name = words[i + 1].strip(",.!?")
                        if potential_name and potential_name[0].isupper():
                            self.conversation_context["claimed_identity"] = potential_name
        
        # Extract purpose
        if "purpose" in update_lower or "here to" in text_lower or "here for" in text_lower:
            self.conversation_context["claimed_purpose"] = intruder_text
        
        # Extract relationship
        relationship_keywords = ["roommate", "friend", "classmate", "colleague", "partner", "sibling"]
        for keyword in relationship_keywords:
            if keyword in text_lower:
                self.conversation_context["relationship_to_owner"] = keyword
                self.conversation_context["positive_indicators"].append(f"Claims to be {keyword}")
        
        # Detect red flags
        if "red flag" in update_lower:
            self.conversation_context["red_flags"].append(context_update)
        
        # Add specific details
        if len(intruder_text.split()) > 5:  # Substantial response
            self.conversation_context["specific_details_provided"].append(intruder_text[:50])
    
    def _rule_based_respond(self, intruder_text):
        """Fallback rule-based system"""
        text_lower = intruder_text.lower()
        
        # Keyword analysis
        hostile_keywords = [
            'none of your business', 'shut up', 'fuck', 'damn', 'hell',
            'get lost', 'leave me alone', "don't care", 'whatever'
        ]
        
        legitimate_keywords = [
            'roommate', 'friend', 'invited', 'waiting for', 'lives here',
            'name is', 'here to meet', 'expected me', 'told me', 'picking up'
        ]
        
        # Check patterns
        if any(keyword in text_lower for keyword in hostile_keywords):
            self.hostile_count += 1
            self._escalate()
            return self._get_fallback_response(), 'ESCALATE'
        
        elif any(keyword in text_lower for keyword in legitimate_keywords):
            # Potentially legitimate - accept if they provide details
            if len(intruder_text.split()) >= 5:
                return "Okay, that seems reasonable. You can proceed.", 'ACCEPT'
            return self._get_fallback_response(), 'MAINTAIN'
        
        return self._get_fallback_response(), 'MAINTAIN'
    
    def _escalate(self):
        """Move to next escalation level"""
        if self.escalation_level.value < 4:
            self.escalation_level = EscalationLevel(self.escalation_level.value + 1)
    
    def _get_fallback_response(self):
        """Get pre-scripted response for current level"""
        responses = {
            EscalationLevel.LEVEL_1_INQUIRY: [
                "Can you please tell me your name and why you're in this room?",
                f"I need to know who you are. This is {self.owner_name}'s private room.",
                "Please explain clearly - who are you here to see?",
            ],
            EscalationLevel.LEVEL_2_SUSPICION: [
                "I'm not satisfied with your answer. Who exactly are you here for?",
                "That doesn't explain much. I need a real answer right now.",
                "This room is monitored. Tell me exactly what you're doing here.",
            ],
            EscalationLevel.LEVEL_3_WARNING: [
                "This is your final warning. Leave this room immediately.",
                "I'm recording this. You need to leave now or I'll alert security.",
                "Leave right now. This is private property and you're trespassing.",
            ],
            EscalationLevel.LEVEL_4_ALERT: [
                "Security alert! I'm calling the authorities right now!",
                "ALARM! Campus security is being notified! Leave immediately!",
                "Police are being called! You are being recorded! Get out!",
            ]
        }
        
        import random
        return random.choice(responses.get(self.escalation_level, ["Please identify yourself."]))
    
    def _get_voice_mode(self):
        """Get appropriate voice mode for TTS"""
        from TexttoSpeech import VoiceMode
        
        if self.escalation_level.value <= 2:
            return VoiceMode.NORMAL
        else:
            return VoiceMode.ALERT
    
    def reset(self):
        """Reset conversation state"""
        # End any ongoing conversation log
        if self.logger.current_conversation:
            self.logger.end_conversation("RESET", "Conversation manually reset")
        
        self.escalation_level = EscalationLevel.LEVEL_1_INQUIRY
        self.conversation_history = []
        self.trusted_conversation_history = []
        self.start_time = None
        self.response_count = 0
        self.evasion_count = 0
        self.hostile_count = 0
        self.permission_granted = False
        
        self.conversation_context = {
            "claimed_identity": None,
            "claimed_purpose": None,
            "relationship_to_owner": None,
            "specific_details_provided": [],
            "red_flags": [],
            "positive_indicators": []
        }
        
        print("[LLM] Conversation reset")
    
    def get_conversation_summary(self):
        """Get detailed summary of the conversation"""
        summary = {
            'escalation_level': self.escalation_level.name,
            'response_count': self.response_count,
            'permission_granted': self.permission_granted,
            'duration': int(time.time() - self.start_time) if self.start_time else 0,
            'context': self.conversation_context,
            'history': self.conversation_history
        }
        return summary