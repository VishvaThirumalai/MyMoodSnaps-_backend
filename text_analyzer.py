from textblob import TextBlob
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import spacy
import re
import json
import torch
import numpy as np
from collections import Counter

class TextAnalyzer:
    def __init__(self, username=""):
        self.username = username
        # Load NLP models
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
        
        # Load summarization pipeline
        try:
            self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        except:
            self.summarizer = None
            print("Warning: Summarizer model not loaded. Using extractive summary fallback.")
        
        # Load emotion detection model (more sophisticated)
        try:
            # Using a model fine-tuned for emotion detection
            self.emotion_classifier = pipeline(
                "text-classification", 
                model="bhadresh-savani/bert-base-uncased-emotion",
                return_all_scores=True
            )
            print("Emotion detection model loaded successfully!")
        except:
            self.emotion_classifier = None
            print("Warning: Emotion detection model not loaded. Using keyword fallback.")
        
        # Load sentiment analysis model
        try:
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english"
            )
        except:
            self.sentiment_analyzer = None
        
        # Enhanced emotion keywords dictionary (as backup)
        self.emotion_keywords = {
            'anger': {
                'keywords': ['angry', 'mad', 'furious', 'annoyed', 'frustrated', 'irritated', 
                           'fight', 'argument', 'shout', 'yell', 'scream', 'hate', 'stupid', 
                           'idiot', 'rage', 'pissed', 'upset', 'confrontation', 'disagreement'],
                'emoji': '😠'
            },
            'sadness': {
                'keywords': ['sad', 'depressed', 'heartbroken', 'grief', 'lonely', 'hurt', 
                           'crying', 'tears', 'miss', 'lost', 'painful', 'miserable', 
                           'unhappy', 'devastated', 'sorrow', 'emotional', 'feeling down',
                           'upset', 'gloomy', 'melancholy', 'disappointed', 'regret',
                           'alone', 'isolated', 'abandoned', 'pain', 'suffering',
                           'weeping', 'sob', 'mourn', 'grieve', 'heartache', 'broken'],
                'emoji': '😢'
            },
            'joy': {
                'keywords': ['happy', 'joy', 'excited', 'wonderful', 'amazing', 'great',
                           'fantastic', 'awesome', 'love', 'delighted', 'pleased', 'glad',
                           'cheerful', 'thrilled', 'ecstatic', 'blessed', 'grateful'],
                'emoji': '😊'
            },
            'love': {
                'keywords': ['love', 'romantic', 'sweet', 'adorable', 'cute', 'heart',
                           'boyfriend', 'girlfriend', 'partner', 'date', 'valentine',
                           'cuddle', 'kiss', 'hug', 'embrace', 'affection'],
                'emoji': '🥰'
            },
            'fear': {
                'keywords': ['scared', 'afraid', 'terrified', 'fear', 'anxious', 'worried',
                           'nervous', 'panicked', 'horror', 'dread', 'frightened'],
                'emoji': '😨'
            },
            'surprise': {
                'keywords': ['surprised', 'shocked', 'amazed', 'astonished', 'stunned',
                           'unexpected', 'sudden', 'wow', 'oh'],
                'emoji': '😲'
            },
            'neutral': {
                'keywords': ['okay', 'fine', 'alright', 'normal', 'regular', 'usual'],
                'emoji': '😐'
            }
        }

    def analyze_with_ai(self, text):
        """Use transformer models to analyze emotion and sentiment"""
        try:
            results = {}
            
            # 1. Use emotion classifier if available
            if self.emotion_classifier:
                emotion_results = self.emotion_classifier(text[:512])[0]  # Limit text length
                
                # Convert to our emotion format
                emotion_mapping = {
                    'anger': 'anger',
                    'sadness': 'sadness', 
                    'joy': 'joy',
                    'love': 'love',
                    'fear': 'fear',
                    'surprise': 'surprise'
                }
                
                # Get top emotion
                top_emotion = max(emotion_results, key=lambda x: x['score'])
                mapped_emotion = emotion_mapping.get(top_emotion['label'], 'neutral')
                
                results['ai_emotion'] = {
                    'emotion': mapped_emotion,
                    'confidence': top_emotion['score'],
                    'all_scores': {emotion_mapping.get(r['label'], r['label']): r['score'] 
                                  for r in emotion_results}
                }
            
            # 2. Use sentiment analyzer
            if self.sentiment_analyzer:
                sentiment = self.sentiment_analyzer(text[:512])[0]
                results['sentiment'] = {
                    'label': sentiment['label'],
                    'score': sentiment['score']
                }
            
            return results
        except Exception as e:
            print(f"Error in AI analysis: {e}")
            return None

    def analyze_scenario_context(self, text):
        """Analyze the scenario context using spaCy"""
        doc = self.nlp(text)
        
        # Extract scenario features
        scenario = {
            'has_conflict': False,
            'has_resolution': False,
            'has_positive_outcome': False,
            'has_negative_outcome': False,
            'temporal_progression': [],
            'key_events': [],
            'relationships': []
        }
        
        # Check for conflict indicators
        conflict_phrases = ['fight', 'argument', 'disagreement', 'confrontation', 'shout', 'yell']
        resolution_phrases = ['decided', 'agreed', 'resolved', 'forgive', 'forgot', 'move on', 
                            'work together', 'calm down', 'realized', 'understood']
        positive_outcome = ['better', 'good', 'great', 'happy', 'glad', 'worked out', 
                           'success', 'learned', 'grew']
        negative_outcome = ['worse', 'bad', 'terrible', 'awful', 'ruined', 'destroyed']
        
        text_lower = text.lower()
        
        # Analyze each sentence for progression
        for sent in doc.sents:
            sent_lower = sent.text.lower()
            
            # Check for conflict
            if any(phrase in sent_lower for phrase in conflict_phrases):
                scenario['has_conflict'] = True
                scenario['key_events'].append({
                    'type': 'conflict',
                    'text': sent.text,
                    'position': sent.start
                })
            
            # Check for resolution
            if any(phrase in sent_lower for phrase in resolution_phrases):
                scenario['has_resolution'] = True
                scenario['key_events'].append({
                    'type': 'resolution',
                    'text': sent.text,
                    'position': sent.start
                })
            
            # Check for outcomes
            if any(phrase in sent_lower for phrase in positive_outcome):
                scenario['has_positive_outcome'] = True
            if any(phrase in sent_lower for phrase in negative_outcome):
                scenario['has_negative_outcome'] = True
        
        # Determine overall scenario type
        if scenario['has_conflict'] and scenario['has_resolution']:
            scenario['type'] = 'conflict_resolution'
        elif scenario['has_conflict'] and not scenario['has_resolution']:
            scenario['type'] = 'unresolved_conflict'
        elif scenario['has_positive_outcome']:
            scenario['type'] = 'positive_experience'
        elif scenario['has_negative_outcome']:
            scenario['type'] = 'negative_experience'
        else:
            scenario['type'] = 'neutral_narrative'
        
        return scenario

    def analyze_mood_with_context(self, text, people=None):
        """Advanced mood analysis using AI, scenario context, and keywords"""
        
        # 1. Get AI-based analysis
        ai_results = self.analyze_with_ai(text)
        
        # 2. Analyze scenario context
        scenario = self.analyze_scenario_context(text)
        
        # 3. Traditional keyword analysis (as backup)
        keyword_scores = self._analyze_with_keywords(text)
        
        # 4. Combine all signals for final mood detection
        final_mood = self._combine_mood_signals(ai_results, scenario, keyword_scores, text)
        
        # Get emoji for final mood
        emoji = self._get_emoji_for_mood(final_mood)
        
        return {
            'mood': final_mood,
            'emoji': emoji,
            'sentiment_score': ai_results.get('sentiment', {}).get('score', 0) if ai_results else 0,
            'scenario_type': scenario.get('type', 'unknown'),
            'has_conflict': scenario.get('has_conflict', False),
            'has_resolution': scenario.get('has_resolution', False),
            'ai_confidence': ai_results.get('ai_emotion', {}).get('confidence', 0) if ai_results else 0
        }

    def _analyze_with_keywords(self, text):
        """Traditional keyword-based analysis (backup method)"""
        text_lower = text.lower()
        scores = {emotion: 0 for emotion in self.emotion_keywords.keys()}
        
        for emotion, data in self.emotion_keywords.items():
            for keyword in data['keywords']:
                if keyword in text_lower:
                    scores[emotion] += text_lower.count(keyword)
        
        return scores

    def _combine_mood_signals(self, ai_results, scenario, keyword_scores, text):
        """Intelligently combine all signals to determine final mood"""
        
        # If AI results are available and confident, use them
        if ai_results and ai_results.get('ai_emotion', {}).get('confidence', 0) > 0.7:
            return ai_results['ai_emotion']['emotion']
        
        # Check scenario type first (context matters!)
        if scenario['type'] == 'conflict_resolution':
            # After a conflict that gets resolved, mood might be relieved or calm
            if 'calm' in text.lower() or 'relieved' in text.lower() or 'better' in text.lower():
                return 'calm'
            elif 'happy' in text.lower() or 'glad' in text.lower():
                return 'happy'
            else:
                return 'neutral'
        
        elif scenario['type'] == 'unresolved_conflict':
            # Unresolved conflict usually leads to sadness or anger
            # Check which emotion is stronger
            sad_count = keyword_scores.get('sadness', 0)
            anger_count = keyword_scores.get('anger', 0)
            
            # Check for sadness indicators in the full text
            sadness_indicators = ['couldn\'t focus', 'awkward', 'quiet', 'barely spoke', 
                                 'thinking about', 'emotional', 'hurt', 'pain']
            for indicator in sadness_indicators:
                if indicator in text.lower():
                    sad_count += 3  # Boost sadness for these contextual clues
            
            if sad_count > anger_count:
                return 'sadness'
            else:
                return 'anger'
        
        # For your specific example: fight that leads to sadness
        # "couldn't focus", "awkward", "quiet", "barely spoke", "thinking about" → these indicate sadness
        fight_led_to_sadness = (
            scenario['has_conflict'] and 
            any(word in text.lower() for word in ['couldn\'t focus', 'awkward', 'quiet', 'barely spoke'])
        )
        
        if fight_led_to_sadness:
            return 'sadness'
        
        # Fallback to keyword scores
        if max(keyword_scores.values()) > 0:
            return max(keyword_scores, key=keyword_scores.get)
        
        # Ultimate fallback to sentiment
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.3:
            return 'joy'
        elif polarity < -0.3:
            return 'sadness'
        else:
            return 'neutral'

    def _get_emoji_for_mood(self, mood):
        """Get appropriate emoji for the detected mood"""
        emoji_map = {
            'anger': '😠',
            'sadness': '😢',
            'joy': '😊',
            'love': '🥰',
            'fear': '😨',
            'surprise': '😲',
            'neutral': '😐',
            'calm': '😌',
            'excited': '🎉',
            'thoughtful': '🤔'
        }
        return emoji_map.get(mood, '😐')

    def detect_people(self, text):
        """Detect people mentioned in the text"""
        doc = self.nlp(text)
        people = []
        
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                # Don't include the user's own name
                if ent.text.lower() != self.username.lower():
                    # Get context around the person
                    start = max(0, ent.start-10)
                    end = min(len(doc), ent.end+10)
                    context = doc[start:end].text
                    
                    # Determine relationship from context
                    relationship = self._infer_relationship(context, ent.text)
                    
                    people.append({
                        'name': ent.text,
                        'context': context,
                        'relationship': relationship
                    })
        
        # Remove duplicates
        unique_people = []
        seen_names = set()
        for person in people:
            if person['name'].lower() not in seen_names:
                seen_names.add(person['name'].lower())
                unique_people.append(person)
        
        return unique_people

    def _infer_relationship(self, context, person_name):
        """Infer relationship from context"""
        context_lower = context.lower()
        
        relationship_keywords = {
            'friend': ['friend', 'buddy', 'pal', 'bestie'],
            'family': ['brother', 'sister', 'mom', 'dad', 'mother', 'father', 'parent'],
            'colleague': ['colleague', 'coworker', 'work', 'office', 'team', 'project'],
            'partner': ['boyfriend', 'girlfriend', 'partner', 'date', 'love'],
            'classmate': ['classmate', 'class', 'college', 'university', 'school']
        }
        
        for rel, keywords in relationship_keywords.items():
            if any(keyword in context_lower for keyword in keywords):
                return rel
        
        return 'acquaintance'

    # ... rest of the methods (summarize_text, extract_timeline, merge_entries, etc.) remain the same

    def summarize_text(self, text, max_length=150):
        """Generate summary of the text"""
        try:
            # Clean and prepare text
            text = text.strip()
            
            if len(text.split()) < 50:  # If text is short, return as is
                return text
            
            # Use transformer for summarization if available
            if self.summarizer:
                summary = self.summarizer(text, max_length=max_length, min_length=30, do_sample=False)
                return summary[0]['summary_text']
            else:
                # Fallback to extractive summarization
                return self._extractive_summary(text)
        except Exception as e:
            print(f"Error in summarization: {e}")
            # Fallback to extractive summarization
            return self._extractive_summary(text)
    
    def _extractive_summary(self, text, num_sentences=3):
        """Simple extractive summarization as fallback"""
        try:
            doc = self.nlp(text)
            sentences = list(doc.sents)
            
            if len(sentences) <= num_sentences:
                return text
            
            # Simple scoring based on sentence length and position
            scored_sentences = []
            for i, sent in enumerate(sentences):
                score = len(sent) * (1 + i/len(sentences))
                scored_sentences.append((score, sent.text))
            
            # Get top sentences
            scored_sentences.sort(reverse=True)
            summary = ' '.join([sent for _, sent in scored_sentences[:num_sentences]])
            
            return summary
        except:
            return text[:200] + "..."

    def extract_timeline(self, text):
        """Extract timeline events from text (basic version)"""
        return self.extract_timeline_with_people(text, [])

    def extract_timeline_with_people(self, text, people):
        """Extract timeline events with people involved"""
        doc = self.nlp(text)
        events = []
        
        # Time patterns
        time_patterns = [
            r'(\d{1,2}):(\d{2})\s*(am|pm)?',
            r'(\d{1,2})\s*(am|pm)',
            r'(morning|afternoon|evening|night|noon|midnight)'
        ]
        
        for sent in doc.sents:
            sent_text = sent.text.lower()
            
            # Check for time mentions
            time_mentioned = None
            for pattern in time_patterns:
                match = re.search(pattern, sent_text, re.IGNORECASE)
                if match:
                    time_mentioned = match.group(0)
                    break
            
            # Find people in this sentence
            people_in_sent = []
            for person in people:
                if person['name'].lower() in sent_text:
                    people_in_sent.append(person['name'])
            
            # Detect emotion for this event
            event_emotion = self._detect_event_emotion(sent_text)
            
            if len(sent_text.split()) > 3:
                events.append({
                    'time': time_mentioned if time_mentioned else 'unknown',
                    'description': sent.text,
                    'type': self._classify_event(sent_text),
                    'emotion': event_emotion,
                    'people_involved': people_in_sent
                })
        
        return events[:10]

    def merge_entries(self, entries):
        """Merge multiple entries for the same day"""
        if not entries:
            return None
        
        if len(entries) == 1:
            return entries[0]
        
        # Sort by creation time
        sorted_entries = sorted(entries, key=lambda x: x['created_at'])
        
        # Combine content with timestamps
        merged_content = ""
        timeline_data = []
        all_people = []
        emotion_timeline = []
        
        for i, entry in enumerate(sorted_entries):
            timestamp = entry['created_at'].strftime("%H:%M") if hasattr(entry['created_at'], 'strftime') else str(entry['created_at'])
            merged_content += f"\n\n--- Entry at {timestamp} ---\n{entry['content']}"
            
            # Add to timeline
            timeline_data.append({
                'time': timestamp,
                'summary': entry.get('summary', ''),
                'mood': entry['mood'],
                'emoji': entry['mood_emoji']
            })
            
            emotion_timeline.append({
                'time': timestamp,
                'mood': entry['mood'],
                'emoji': entry['mood_emoji']
            })
            
            # Collect people from this entry
            if 'people_mentioned' in entry:
                all_people.extend(entry['people_mentioned'])
        
        # Generate merged summary
        merged_summary = self.generate_merged_summary(sorted_entries)
        
        # Calculate overall mood (weighted by recency)
        overall_mood = self.calculate_overall_mood(sorted_entries)
        
        # Remove duplicate people
        unique_people = []
        seen = set()
        for person in all_people:
            if isinstance(person, dict) and person.get('name', '').lower() not in seen:
                seen.add(person.get('name', '').lower())
                unique_people.append(person)
        
        return {
            'merged_content': merged_content,
            'merged_summary': merged_summary,
            'overall_mood': overall_mood['mood'],
            'overall_mood_emoji': overall_mood['emoji'],
            'timeline_data': timeline_data,
            'people_mentioned': unique_people,
            'emotion_timeline': emotion_timeline,
            'entry_count': len(sorted_entries)
        }

    def generate_merged_summary(self, entries):
        """Generate a summary that combines all entries"""
        if len(entries) == 1:
            return entries[0].get('summary', entries[0]['content'][:200])
        
        # Create a combined text with timestamps
        combined_text = "Today's story in chronological order:\n\n"
        for entry in entries:
            time = entry['created_at'].strftime("%H:%M") if hasattr(entry['created_at'], 'strftime') else str(entry['created_at'])
            combined_text += f"[{time}] {entry['content']}\n\n"
        
        # Use summarizer if text is long enough
        if len(combined_text.split()) > 100 and self.summarizer:
            try:
                summary = self.summarizer(combined_text, max_length=200, min_length=50, do_sample=False)
                return summary[0]['summary_text']
            except:
                pass
        
        # Fallback: extractive summary
        return self._extractive_summary(combined_text, num_sentences=5)

    def calculate_overall_mood(self, entries):
        """Calculate overall mood weighted by recency"""
        if not entries:
            return {'mood': 'neutral', 'emoji': '😐'}
        
        # Weight more recent entries higher
        weights = []
        moods = []
        
        for i, entry in enumerate(entries):
            weight = (i + 1) / len(entries)  # Later entries get higher weight
            weights.append(weight)
            moods.append(entry['mood'])
        
        # Count weighted moods
        mood_score = {}
        for mood, weight in zip(moods, weights):
            mood_score[mood] = mood_score.get(mood, 0) + weight
        
        # Get mood with highest weighted score
        overall_mood = max(mood_score, key=mood_score.get)
        
        return {
            'mood': overall_mood,
            'emoji': self.emotion_keywords.get(overall_mood, {}).get('emoji', '😐')
        }

    def _detect_event_emotion(self, text):
        """Detect emotion for a specific event"""
        for emotion, data in self.emotion_keywords.items():
            if any(keyword in text for keyword in data['keywords']):
                return emotion
        return 'neutral'

    def _classify_event(self, text):
        """Classify the type of event"""
        keywords = {
            'work': ['work', 'meeting', 'office', 'project', 'deadline', 'boss', 'colleague'],
            'personal': ['home', 'family', 'friend', 'call', 'message', 'talk', 'spent time'],
            'food': ['eat', 'breakfast', 'lunch', 'dinner', 'snack', 'coffee', 'restaurant', 'cafe'],
            'leisure': ['movie', 'game', 'play', 'walk', 'gym', 'exercise', 'watch', 'listen'],
            'travel': ['go', 'drive', 'ride', 'flight', 'bus', 'train', 'commute', 'arrive'],
            'conflict': ['fight', 'argue', 'disagree', 'confront', 'shout', 'yell', 'angry'],
            'romance': ['date', 'romantic', 'love', 'cuddle', 'kiss', 'hug', 'partner']
        }
        
        for event_type, words in keywords.items():
            if any(word in text for word in words):
                return event_type
        
        return 'other'