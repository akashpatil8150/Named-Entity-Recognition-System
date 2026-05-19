from flask import Flask, render_template, request, jsonify
from ner_system_hybrid import HybridNERSystem
import json
import re
from datetime import datetime
import nltk

app = Flask(__name__)

# Initialize the hybrid NER system
print("Initializing Hybrid NER System...")
ner_system = HybridNERSystem()
print("✅ NER System ready!")

# Entity type information for display
ENTITY_INFO = {
    "PER": {"name": "Person", "description": "Person name", "color": "bg-blue-100 text-blue-800 border-blue-200"},
    "ORG": {"name": "Organization", "description": "Organization", "color": "bg-green-100 text-green-800 border-green-200"},
    "LOC": {"name": "Location", "description": "Location", "color": "bg-purple-100 text-purple-800 border-purple-200"},
    "MISC": {"name": "Miscellaneous", "description": "Miscellaneous entity", "color": "bg-yellow-100 text-yellow-800 border-yellow-200"},
    "DATE": {"name": "Date", "description": "Date", "color": "bg-red-100 text-red-800 border-red-200"},
    "TIME": {"name": "Time", "description": "Time", "color": "bg-orange-100 text-orange-800 border-orange-200"},
    "MOBILE": {"name": "Mobile", "description": "Indian mobile number", "color": "bg-pink-100 text-pink-800 border-pink-200"},
    "EMAIL": {"name": "Email", "description": "Email address", "color": "bg-indigo-100 text-indigo-800 border-indigo-200"},
    "URL": {"name": "URL", "description": "Website URL", "color": "bg-cyan-100 text-cyan-800 border-cyan-200"},
    "MONEY": {"name": "Money", "description": "Currency amount", "color": "bg-emerald-100 text-emerald-800 border-emerald-200"}
}

@app.route("/", methods=["GET", "POST"])
def index():
    results = []
    text = ""
    error = None
    preprocessing_info = None
    entity_counts = {}

    if request.method == "POST":
        try:
            text = request.form.get("text", "").strip()
            
            if not text:
                error = "Please enter some text to analyze."
            else:
                # Use the advanced NER system
                analysis_result = ner_system.analyze_text(text)
                
                # Extract results
                entities = analysis_result['entities']
                preprocessing_info = analysis_result['preprocessing_info']
                entity_counts = analysis_result['entity_counts']
                
                # Format results for display
                for entity in entities:
                    results.append({
                        "word": entity['text'],
                        "tag": entity['label'],
                        "name": ENTITY_INFO.get(entity['label'], {}).get('name', entity['label']),
                        "description": entity['description'],
                        "score": entity['confidence_percent'],
                        "color": entity['color'],
                        "start": entity['start_pos'],
                        "end": entity['end_pos'],
                        "source": entity['source'].upper()
                    })
                
        except Exception as e:
            error = f"Error processing text: {str(e)}"

    return render_template("index.html", 
                         text=text, 
                         results=results, 
                         error=error,
                         preprocessing_info=preprocessing_info,
                         entity_counts=entity_counts,
                         entity_info=ENTITY_INFO)

@app.route("/api/analyze", methods=["POST"])
def analyze_api():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        text = data.get("text", "").strip()
        
        if not text:
            return jsonify({"error": "Text is required"}), 400
        
        # Use the advanced NER system
        analysis_result = ner_system.analyze_text(text)
        
        # Format results for API response
        api_results = []
        for entity in analysis_result['entities']:
            api_results.append({
                "text": entity['text'],
                "label": entity['label'],
                "start_pos": entity['start_pos'],
                "end_pos": entity['end_pos'],
                "confidence": entity['confidence_percent'],
                "source": entity['source']
            })
        
        response_data = {
            "original_text": analysis_result['original_text'],
            "processed_text": analysis_result['processed_text'],
            "entities": api_results,
            "entity_counts": analysis_result['entity_counts'],
            "preprocessing_info": analysis_result['preprocessing_info']
        }
        
        return jsonify(response_data), 200
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 7860))
    app.run(debug=False, host="0.0.0.0", port=port)