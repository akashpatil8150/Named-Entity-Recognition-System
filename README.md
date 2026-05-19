---
title: Named Entity Recognition
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: NER using Flair + Regex with 40K Indian names
---

# Advanced NER System - Flair + Regex + 40K Indian Names

A Named Entity Recognition system combining **Flair** deep learning with **regex patterns** and a **40,000+ Indian names database**. Built with Flask.

## Supported Entity Types

- **PERSON** - Person names (Narendra Modi, Sundar Pichai)
- **ORGANIZATION** - Companies, institutions (Google, Infosys)
- **LOCATION** - Cities, countries (Mumbai, Delhi)
- **DATE** - Multiple date formats
- **TIME** - 12/24-hour formats
- **MOBILE** - Indian mobile numbers (+91 9876543210)
- **EMAIL** - Email addresses
- **URL** - Website URLs
- **MONEY** - Currency amounts

## API Usage

POST /api/analyze

## Tech Stack

Flask 3.0, Flair 0.13, PyTorch 2.1, NLTK 3.8, Docker
