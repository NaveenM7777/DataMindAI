#!/bin/bash
# Run from the DataMindAI project root (Mac/Linux/Git Bash)
rm -f app/chatbot.py app/grok_chat.py app/grok_client.py app/model_utils.py app/test_grok.py \
      config/gemini_config.py tests/test_summary.py tests/test_upload.py
rm -rf catboost_info notebooks prompts rag
echo "Cleanup done."
