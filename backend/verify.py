import google.generativeai as genai
from google.generativeai import types
import requests
import os
import re
import json

from utils import GEMINI_API_KEY

# 1. Configure the API key
genai.configure(api_key=GEMINI_API_KEY)

# 2. Create a reusable model instance
# Note: 'gemini-1.5-flash' is the modern equivalent of the preview model you were using.
text_model = genai.GenerativeModel('gemini-1.5-flash')
vision_model = genai.GenerativeModel('gemini-1.5-flash') # This model handles both text and images


def generate_text_check_prompt(news_text:str="", search_results:list=[]):
    prompt = f"Check if this news is true: \"{news_text}\"\n\n"
    prompt += "Supporting search results:\n"

    for i, result in enumerate(search_results, 1):
        prompt += f"{i}. Title: {result['title']}\n"
        prompt += f"   Snippet: {result['snippet']}\n"
        prompt += f"   Link: {result['link']}\n\n"

    prompt += (
        "Analyze and respond in this exact JSON format:\n"
        "{\n"
        "  \"truth_score\": int (0-100),\n"
        "  \"verdict\": \"Likely True | Possibly Fake | Unverifiable\",\n"
        "  \"reason\": \"short explanation\",\n"
        "  \"evidence_links\": [\"link1\", \"link2\"]\n"
        "}"
    )
    return prompt

def generate_image_check_prompt(query:str="",search_results:list=[])->str:
    prompt = f"""This image has been claimed to show the following:
    "{query or 'No text claim provided'}"

    Based on the image and the recent news articles below and your existing data and knowledge, decide if this image is authentic and related to a real incident.

    News articles:
    """

    for i, result in enumerate(search_results, 1):
            prompt += f"{i}. {result['title']}\nSnippet: {result['snippet']}\nLink: {result['link']}\n\n"

    prompt += """
    Respond in this JSON format:
    {
      "truth_score": int (0-100),
      "verdict": "Likely True | Possibly Fake | Unverifiable",
      "reason": "short explanation",
      "evidence_links": ["link1", "link2"]
    }
    """
    return prompt

def generate_social_check_prompt(query:str="",search_results:list=[])->str:
    prompt = f"""This news has been claimed to show the following:
    "{query or 'No text claim provided'}"

    Based on the claim and the recent news articles below and your existing data and knowledge, decide if this claim is authentic and related to a real incident.

    News articles:
    """

    for i, result in enumerate(search_results, 1):
            prompt += f"{i}. {result['title']}\nSnippet: {result['snippet']}\nLink: {result['link']}\n\n"

    prompt += """
    Respond in this JSON format:
    {
      "truth_score": int (0-100),
      "verdict": "Likely True | Possibly Fake | Unverifiable",
      "reason": "short explanation",
      "evidence_links": ["link1", "link2"]
    }
    """
    return prompt

def extract_json(text:str=""):
    try:
        # Improved regex to handle markdown code blocks
        match = re.search(r"```json\n(\{.*?\})\n```", text, re.DOTALL)
        if not match:
            match = re.search(r"(\{.*?\})", text, re.DOTALL)

        if match:
            json_str = match.group(1)
            return json.loads(json_str)
        return {"error": "No JSON object found in the response."}
    except Exception as e:
        return {"error": f"Failed to parse response: {str(e)}"}

def analyze_text_news(news_text, search_results):
    prompt = generate_text_check_prompt(news_text, search_results)
    
    try:
        # 3. Use the model.generate_content method
        response = text_model.generate_content(prompt)
        result = extract_json(response.text)
    except Exception as e:
        result = {"error": f"Could not get Gemini response: {str(e)}"}
    return result

def analyze_image_news(image_path:str="",claim_text:str="",search_results:list=[]):
    ext=os.path.splitext(image_path)[-1][1:]
    with open(image_path, 'rb') as f:
        image_bytes = f.read()
        
    prompt=generate_image_check_prompt(query=claim_text,search_results=search_results)
    
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=f'image/{ext}',
    )
    
    try:
        # 4. Use the model.generate_content method for multimodal input
        response = vision_model.generate_content([image_part, prompt])
        result = extract_json(response.text)
    except Exception as e:
        result = {"error": f"Could not get Gemini response: {str(e)}"}
    
    return result

def analyze_social_news(image_path:str="",claim_text:str="",search_results:list=[]):
    try:
        image_bytes = requests.get(image_path, timeout=10).content
        
        # Simple MIME type detection, default to jpeg
        content_type = requests.head(image_path, timeout=10).headers.get('Content-Type', 'image/jpeg')
        mime_type = content_type if content_type.startswith('image/') else 'image/jpeg'

        image_part = types.Part.from_bytes(
            data=image_bytes, mime_type=mime_type
        )
            
        prompt = generate_social_check_prompt(query=claim_text, search_results=search_results)
        
        response = vision_model.generate_content([prompt, image_part])
        result = extract_json(response.text)
    except Exception as e:
        result = {"error": f"Could not analyze social media post: {str(e)}"}

    return result