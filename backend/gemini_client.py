import os
from google import genai
from dotenv import load_dotenv
from google.genai import types
from duckduckgo_search import DDGS
from google.api_core import exceptions

load_dotenv()

# class that manages gemini api
class Gemini:

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file")
        
        self.client = genai.Client(api_key=self.api_key)
        
        self.model_id = "gemini-2.5-flash"

        self.system_instruction = (
            "You are an expert Study Planner AI. "
            "Create detailed, realistic study schedules. "
            "If web search results are provided, USE THEM to ground your advice."
        )

        self.chat = self.client.chats.create(
            model=self.model_id,
            config=types.GenerateContentConfig(
                system_instruction=self.system_instruction
            )
        )


    # search web using duckgogo
    def web_search(self, query):
        if query=="":
            return None
        
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=6))
            if not results:
                return None

            formatted_res = "Here are the web search results:\n\n"
            for idx, result in enumerate(results, start=1):
                title = result.get('title', 'No Title')
                href = result.get('href', 'No Link')
                body = result.get('body', 'No Summary')
                formatted_res += f"[{idx}] {title} ({href})\n{body}\n\n"
            return formatted_res

        except Exception as e:
            print(f"Search error: {e}")
            return None


    # generate gemini response
    def generate_response(self, user_input):
        search_results = ""
        if any(keyword in user_input.lower() for keyword in ["search", "plan", "schedule", "quiz", "create"]):
            search_results = self.web_search(user_input)

        full_prompt = f"User Query: {user_input}"
        
        if search_results:
            full_prompt += f"\n\nContext from Web Search:\n{search_results}"

        try:
            response = self.chat.send_message(full_prompt)
            return response.text
        
        except exceptions.ResourceExhausted:
            print("Quota exceeded!")
            return "I am currently overloaded with requests. Please wait 1 minute and try again."
            
        except Exception as e:
            print(f"Gemini API Error: {e}")
            return "Error encountered while communicating with Gemini."