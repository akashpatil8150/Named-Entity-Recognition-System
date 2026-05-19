"""
Hybrid Named Entity Recognition (NER) System
Using Flair's fast model for core NER tags (PER, LOC, ORG, MISC) and regex for other entities
"""

import re
import nltk
import json
import os
from datetime import datetime

class HybridNERSystem:
    def __init__(self):
        """Initialize the hybrid NER system with Flair fast model and regex patterns"""
        print("Initializing Hybrid NER System...")
        
        # Set environment variables to avoid some import issues
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        
        self.flair_available = False
        self.tagger = None
        self.model_type = "none"
        
        # Load Indian names database
        print("Loading Indian names database...")
        try:
            from indian_names_database import ALL_INDIAN_NAMES
            self.indian_names = ALL_INDIAN_NAMES
            print(f"✓ Loaded {len(self.indian_names):,} Indian names")
        except Exception as e:
            print(f"⚠️  Could not load Indian names database: {e}")
            self.indian_names = set()
        
        # Try to import and initialize Flair with fine-tuned or fast model
        try:
            print("Loading Flair NER model...")
            from flair.data import Sentence
            from flair.models import SequenceTagger
            
            # Check if fine-tuned model exists
            fine_tuned_model_path = "models/ner-indian/final-model.pt"
            
            if os.path.exists(fine_tuned_model_path):
                print(f"✓ Found fine-tuned model: {fine_tuned_model_path}")
                print("  Loading fine-tuned model (Indian dataset)...")
                self.tagger = SequenceTagger.load(fine_tuned_model_path)
                self.model_type = "fine-tuned"
                print("✓ Fine-tuned model loaded successfully!")
            else:
                print("  Fine-tuned model not found, using pre-trained model...")
                # Load the fast model as fallback
                self.tagger = SequenceTagger.load("flair/ner-english-fast")
                self.model_type = "pre-trained"
                print("✓ Pre-trained Flair fast model loaded successfully!")
            
            self.Sentence = Sentence
            self.flair_available = True
            
        except Exception as e:
            print(f"❌ Flair import failed: {e}")
            print("Will use regex-only mode")
            self.flair_available = False
            self.model_type = "none"
            
        except Exception as e:
            print(f"❌ Flair import failed: {e}")
            print("Will use regex-only mode")
            self.flair_available = False
        
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            print("Downloading NLTK punkt tokenizer...")
            nltk.download('punkt')
        
        print("✓ NLP preprocessing tools initialized!")
        
        # Entity type mappings for display
        self.entity_colors = {
            'PER': 'bg-blue-100 text-blue-800 border-blue-200',
            'LOC': 'bg-purple-100 text-purple-800 border-purple-200',
            'ORG': 'bg-green-100 text-green-800 border-green-200', 
            'MISC': 'bg-yellow-100 text-yellow-800 border-yellow-200',
            'DATE': 'bg-red-100 text-red-800 border-red-200',
            'TIME': 'bg-orange-100 text-orange-800 border-orange-200',
            'MOBILE': 'bg-pink-100 text-pink-800 border-pink-200',
            'EMAIL': 'bg-indigo-100 text-indigo-800 border-indigo-200',
            'URL': 'bg-cyan-100 text-cyan-800 border-cyan-200',
            'MONEY': 'bg-emerald-100 text-emerald-800 border-emerald-200'
        }
        
        self.entity_descriptions = {
            'PER': 'Person name',
            'LOC': 'Location name',
            'ORG': 'Organization name',
            'MISC': 'Other name',
            'DATE': 'Date',
            'TIME': 'Time',
            'MOBILE': 'Mobile number',
            'EMAIL': 'Email address',
            'URL': 'Website URL',
            'MONEY': 'Currency amount'
        }
        
        if self.flair_available:
            print(f"✅ Hybrid NER System ready with {self.model_type} Flair model!")
        else:
            print("✅ Regex-only NER System ready!")
    
    def clean_text(self, text):
        """Basic text cleaning while preserving entity structure"""
        text = re.sub(r'\s+', ' ', text.strip())
        text = re.sub(r'([.!?])\s*([a-z])', r'\1 \2', text)
        return text
    
    def smart_case_normalization(self, text):
        """Smart case normalization using comprehensive Indian names database"""
        # Don't change text that's already properly capitalized
        if any(c.isupper() for c in text):
            return text
        
        # For all lowercase text, apply smart capitalization
        words = text.split()
        normalized_words = []
        
        for i, word in enumerate(words):
            word_clean = re.sub(r'[^\w]', '', word.lower())
            
            # Capitalize first word of sentence
            if i == 0:
                normalized_words.append(word.capitalize())
            # Check against Indian names database
            elif word_clean in self.indian_names:
                normalized_words.append(word.capitalize())
            # Capitalize after sentence endings
            elif i > 0 and any(p in words[i-1] for p in '.!?'):
                normalized_words.append(word.capitalize())
            else:
                normalized_words.append(word)
        
        return ' '.join(normalized_words)
    
    def preprocess_text(self, text):
        """Basic NLP preprocessing with smart case normalization"""
        original_text = text
        text = self.clean_text(text)
        text = self.smart_case_normalization(text)
        
        from nltk.tokenize import word_tokenize, sent_tokenize
        tokens = word_tokenize(text)
        sentences = sent_tokenize(text)
        
        return {
            'original': original_text,
            'processed': text,
            'tokens': tokens,
            'sentences': sentences
        }
    
    def extract_entities_flair(self, text):
        """Extract core NER entities using Flair fast model"""
        if not self.flair_available:
            return []
        
        try:
            sentence = self.Sentence(text)
            self.tagger.predict(sentence)
            
            flair_entities = []
            for entity in sentence.get_spans('ner'):
                flair_entities.append({
                    'text': entity.text,
                    'label': entity.get_label('ner').value,
                    'start_pos': entity.start_position,
                    'end_pos': entity.end_position,
                    'confidence': entity.get_label('ner').score,
                    'source': 'flair'
                })
            
            return flair_entities
        except Exception as e:
            print(f"⚠️  Flair prediction failed: {e}")
            return []
    
    def detect_regex_entities(self, text):
        """Detect additional entities using regex patterns"""
        regex_entities = []
        
        # Indian mobile number patterns - prioritize longer matches (with country code)
        mobile_patterns = [
            (r'\+91[-\s]?[6-9]\d{9}', 0.98),  # +91 followed by 10 digits (highest priority)
            (r'\b0[6-9]\d{9}\b', 0.95),       # 11 digits starting with 0 then 6,7,8,9
            (r'\b[6-9]\d{9}\b', 0.92),        # 10 digits starting with 6,7,8,9 (lowest priority)
        ]
        
        mobile_matches = []
        for pattern, confidence in mobile_patterns:
            for match in re.finditer(pattern, text):
                mobile_matches.append({
                    'text': match.group(),
                    'label': 'MOBILE',
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': confidence,
                    'source': 'regex'
                })
        
        # Remove overlapping mobile matches, keeping the longer/higher confidence ones
        mobile_matches = self.remove_overlapping_entities(mobile_matches)
        regex_entities.extend(mobile_matches)
        
        # Date patterns - prioritize longer matches (full month names over abbreviations)
        date_patterns = [
            (r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{2,4}\b', 0.95),  # Full month name first (higher priority)
            (r'\b\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{2,4}\b', 0.94),  # Day first with full month
            (r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4}\b', 0.92),  # Abbreviated month
            (r'\b\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4}\b', 0.91),  # Day first with abbreviated month
            (r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b', 0.90),    # YYYY/MM/DD
            (r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', 0.89),  # DD/MM/YYYY, MM/DD/YYYY
            (r'\bsince\s+(19|20)\d{2}\b', 0.88),           # "since 2023"
            (r'\bin\s+(19|20)\d{2}\b', 0.87),              # "in 2023"
            (r'\b(19|20)\d{2}\b', 0.85),                   # Standalone year (lowest priority)
        ]
        
        date_matches = []
        for pattern, confidence in date_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                date_matches.append({
                    'text': match.group(),
                    'label': 'DATE',
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': confidence,
                    'source': 'regex'
                })
        
        # Remove overlapping date matches, keeping the longer/higher confidence ones
        date_matches = self.remove_overlapping_entities(date_matches)
        regex_entities.extend(date_matches)
        
        # Time patterns - prioritize longer matches (12-hour format with AM/PM over 24-hour)
        time_patterns = [
            (r'\b(1[0-2]|0?[1-9]):[0-5][0-9]\s*(AM|PM|am|pm)\b', 0.95),  # 12-hour format with AM/PM (higher priority)
            (r'\b(1[0-2]|0?[1-9])\s*(AM|PM|am|pm)\b', 0.90),  # Hour only with AM/PM
            (r'\b([01]?[0-9]|2[0-3]):[0-5][0-9]\b', 0.85),  # 24-hour format (lower priority)
        ]
        
        time_matches = []
        for pattern, confidence in time_patterns:
            for match in re.finditer(pattern, text):
                time_matches.append({
                    'text': match.group(),
                    'label': 'TIME',
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': confidence,
                    'source': 'regex'
                })
        
        # Remove overlapping time matches, keeping the longer/higher confidence ones
        time_matches = self.remove_overlapping_entities(time_matches)
        regex_entities.extend(time_matches)
        
        # Temporal expressions (tomorrow, yesterday, today, next week, etc.)
        temporal_patterns = [
            (r'\b(tomorrow|yesterday|today)\b', 0.90),
            (r'\b(next|last)\s+(week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', 0.88),
            (r'\bthis\s+(week|month|year|morning|afternoon|evening|night)\b', 0.87),
        ]
        
        for pattern, confidence in temporal_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                regex_entities.append({
                    'text': match.group(),
                    'label': 'DATE',
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': confidence,
                    'source': 'regex'
                })
        
        # Email patterns
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        for match in re.finditer(email_pattern, text):
            regex_entities.append({
                'text': match.group(),
                'label': 'EMAIL',
                'start_pos': match.start(),
                'end_pos': match.end(),
                'confidence': 0.95,
                'source': 'regex'
            })
        
        # URL patterns
        url_patterns = [
            r'https?://[^\s<>"{}|\\^`\[\]]+',
            r'www\.[^\s<>"{}|\\^`\[\]]+',
            r'\b[a-zA-Z0-9-]+\.(com|org|net|edu|gov|mil|int|co|io|ai|tech|dev)\b'
        ]
        
        for pattern in url_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                regex_entities.append({
                    'text': match.group(),
                    'label': 'URL',
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': 0.85,
                    'source': 'regex'
                })
        
        # Money patterns
        money_patterns = [
            r'₹\s*\d+(?:,\d{3})*(?:\.\d{2})?',  # Indian Rupee
            r'\$\s*\d+(?:,\d{3})*(?:\.\d{2})?',  # US Dollar
            r'€\s*\d+(?:,\d{3})*(?:\.\d{2})?',   # Euro
            r'£\s*\d+(?:,\d{3})*(?:\.\d{2})?',   # British Pound
            r'\b\d+(?:,\d{3})*(?:\.\d{2})?\s*(rupees?|dollars?|euros?|pounds?)\b'
        ]
        
        for pattern in money_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                regex_entities.append({
                    'text': match.group(),
                    'label': 'MONEY',
                    'start_pos': match.start(),
                    'end_pos': match.end(),
                    'confidence': 0.90,
                    'source': 'regex'
                })
        
        return regex_entities
    
    def remove_overlapping_entities(self, entities):
        """Remove overlapping entities, keeping the longer/higher confidence ones"""
        if not entities:
            return entities
        
        # Sort by start position, then by length (longer first), then by confidence (higher first)
        entities.sort(key=lambda x: (x['start_pos'], -(x['end_pos'] - x['start_pos']), -x['confidence']))
        
        filtered_entities = []
        for entity in entities:
            overlap = False
            for existing in filtered_entities:
                # Check for overlap
                if (entity['start_pos'] < existing['end_pos'] and 
                    entity['end_pos'] > existing['start_pos']):
                    overlap = True
                    break
            
            if not overlap:
                filtered_entities.append(entity)
        
        return filtered_entities
    
    def merge_entities(self, flair_entities, regex_entities):
        """Merge Flair and regex entities, avoiding overlaps"""
        all_entities = []
        
        # Add all Flair entities first (they have priority for PER, LOC, ORG, MISC)
        for entity in flair_entities:
            all_entities.append(entity)
        
        # Add regex entities that don't overlap with Flair entities
        for regex_entity in regex_entities:
            overlap = False
            for flair_entity in flair_entities:
                # Check for overlap
                if (regex_entity['start_pos'] < flair_entity['end_pos'] and 
                    regex_entity['end_pos'] > flair_entity['start_pos']):
                    overlap = True
                    break
            
            if not overlap:
                all_entities.append(regex_entity)
        
        # Sort by start position
        all_entities.sort(key=lambda x: x['start_pos'])
        
        return all_entities
    
    def analyze_text(self, text):
        """Complete NER analysis using Flair for core entities and regex for others"""
        # Step 1: Preprocess text
        preprocessed = self.preprocess_text(text)
        
        # Step 2: Extract core entities using Flair (PER, LOC, ORG, MISC)
        flair_entities = self.extract_entities_flair(preprocessed['processed'])
        
        # Step 3: Extract additional entities using regex (DATE, TIME, MOBILE, EMAIL, URL, MONEY)
        regex_entities = self.detect_regex_entities(text)
        
        # Step 4: Merge entities
        merged_entities = self.merge_entities(flair_entities, regex_entities)
        
        # Step 5: Add display information
        for entity in merged_entities:
            entity['color'] = self.entity_colors.get(entity['label'], 'bg-gray-100 text-gray-800 border-gray-200')
            entity['description'] = self.entity_descriptions.get(entity['label'], 'Unknown entity type')
            entity['confidence_percent'] = round(entity['confidence'] * 100, 2)
        
        return {
            'original_text': text,
            'processed_text': preprocessed['processed'],
            'entities': merged_entities,
            'preprocessing_info': {
                'tokens': len(preprocessed['tokens']),
                'sentences': len(preprocessed['sentences']),
                'was_normalized': preprocessed['processed'] != preprocessed['original'],
                'flair_available': self.flair_available,
                'model_type': self.model_type
            },
            'entity_counts': self._count_entities_by_type(merged_entities)
        }
    
    def _count_entities_by_type(self, entities):
        """Count entities by type"""
        counts = {}
        for entity in entities:
            label = entity['label']
            counts[label] = counts.get(label, 0) + 1
        return counts
    
    def get_bio_tags(self, text):
        """Get BIO tags for the text"""
        if not self.flair_available:
            return []
        
        try:
            sentence = self.Sentence(text)
            self.tagger.predict(sentence)
            
            bio_tags = []
            current_pos = 0
            
            for token in sentence.tokens:
                token_text = token.text
                token_start = text.find(token_text, current_pos)
                token_end = token_start + len(token_text)
                
                # Check if token is part of any entity
                tag = 'O'
                for entity in sentence.get_spans('ner'):
                    if (token_start >= entity.start_position and 
                        token_end <= entity.end_position):
                        entity_label = entity.get_label('ner').value
                        if token_start == entity.start_position:
                            tag = f'B-{entity_label}'
                        else:
                            tag = f'I-{entity_label}'
                        break
                
                bio_tags.append({
                    'token': token_text,
                    'tag': tag,
                    'start': token_start,
                    'end': token_end
                })
                
                current_pos = token_end
            
            return bio_tags
        except Exception as e:
            print(f"⚠️  BIO tagging failed: {e}")
            return []

# Alias for compatibility
AdvancedNERSystem = HybridNERSystem

# Example usage and testing
if __name__ == "__main__":
    # Initialize the NER system
    ner_system = HybridNERSystem()
    
    # Test examples
    test_texts = [
        "George Washington went to Washington",
        "My name is Akash Patil and I work at Google in Mumbai.",
        "Contact John Smith at john@example.com or call +91 9876543210.",
        "The meeting is on 15/03/2024 at 2:30 PM. Budget is ₹50,000.",
        "Visit www.google.com or Microsoft headquarters in Seattle."
    ]
    
    print("🚀 Hybrid NER System Test Results")
    print("=" * 80)
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n📝 Test {i}: {text}")
        print("-" * 60)
        
        # Analyze text
        result = ner_system.analyze_text(text)
        
        print(f"Original: {result['original_text']}")
        if result['preprocessing_info']['was_normalized']:
            print(f"Processed: {result['processed_text']}")
        
        print(f"\n🔍 Found {len(result['entities'])} entities:")
        
        for entity in result['entities']:
            print(f"  • {entity['text']:<20} | {entity['label']:<8} | {entity['confidence_percent']:>6.2f}% | {entity['source']}")
        
        print(f"\n📊 Entity counts: {result['entity_counts']}")
    
    print("\n✅ All tests completed successfully!")