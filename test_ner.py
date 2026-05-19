"""
Test script for the Hybrid NER system
"""

from ner_system_hybrid import HybridNERSystem

def test_hybrid_ner_system():
    print("🚀 Testing Hybrid NER System")
    print("=" * 50)
    
    # Initialize NER system
    ner_system = HybridNERSystem()
    
    # Test cases with expected Flair entities
    test_texts = [
        "George Washington went to Washington",
        "My name is Akash Patil and I work at Google in Mumbai.",
        "Contact John Smith at john@example.com or call +91 9876543210.",
        "The meeting is on 15/03/2024 at 2:30 PM. Budget is ₹50,000.",
        "Visit www.google.com or Microsoft headquarters in Seattle."
    ]
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n📝 Test {i}: {text}")
        print("-" * 60)
        
        # Analyze text
        result = ner_system.analyze_text(text)
        
        print(f"🔍 Found {len(result['entities'])} entities:")
        
        # Group by source
        flair_entities = [e for e in result['entities'] if e['source'] == 'flair']
        regex_entities = [e for e in result['entities'] if e['source'] == 'regex']
        
        if flair_entities:
            print("  Flair entities (PER, LOC, ORG, MISC):")
            for entity in flair_entities:
                print(f"    • {entity['text']:<20} | {entity['label']:<8} | {entity['confidence_percent']:>6.2f}%")
        
        if regex_entities:
            print("  Regex entities (DATE, TIME, MOBILE, EMAIL, URL, MONEY):")
            for entity in regex_entities:
                print(f"    • {entity['text']:<20} | {entity['label']:<8} | {entity['confidence_percent']:>6.2f}%")
        
        print(f"📊 Entity counts: {result['entity_counts']}")
    
    print("\n✅ All tests completed successfully!")
    print("\n🌐 To test the web interface:")
    print("1. Run: python app.py")
    print("2. Open browser: http://127.0.0.1:5000")
    print("3. Or use the batch file: run_app.bat")
    print("\n📋 Entity Types:")
    print("  Flair Model: PER (person), LOC (location), ORG (organization), MISC (other)")
    print("  Regex Patterns: DATE, TIME, MOBILE, EMAIL, URL, MONEY")

if __name__ == "__main__":
    test_hybrid_ner_system()