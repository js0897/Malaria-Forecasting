import streamlit as st
from google import genai
from google.genai import types
from malaria_agent import ask_malaria_ai


# ---------------------------------------------------------
# Gemini client
# ---------------------------------------------------------

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
except Exception:
    gemini_client = None


# ---------------------------------------------------------
# Application knowledge
# ---------------------------------------------------------

APP_KNOWLEDGE = """
You are the AI assistant for the Malaria Risk Forecasting
and Early Warning System.

ABOUT THE APPLICATION:
This is a Streamlit-based AI application for malaria forecasting,
risk assessment, and GeoAI-based visualization, with a focus on
North-Eastern India.

APPLICATION PURPOSE:
The application supports malaria surveillance and forecasting by
using historical malaria data and machine learning/deep learning
forecasting methods. It provides forecasting results and state-level
malaria risk visualization.

FORECASTING:
The forecasting component uses the N-BEATS deep learning model.
The system uses historical malaria case data to generate future
forecasts.

GEOAI:
The application includes a GeoAI component for visualizing malaria
risk at the state level. The risk visualization helps users understand
the spatial distribution of malaria risk.

DATA:
The application works with historical malaria surveillance data,
including monthly malaria case information and forecasting-related
variables where applicable.

AI ASSISTANT ROLE:
Help users understand:

1. How the application works.
2. What the forecasting section does.
3. What N-BEATS is and why it is used.
4. How malaria forecasts should be interpreted.
5. What the GeoAI/risk visualization represents.
6. How users should interact with the application.
7. What the available results mean.
8. General questions about malaria forecasting and the application's
   machine-learning workflow.

IMPORTANT RULES:
- Answer based on the application information provided here.
- Do not invent features that are not described.
- Do not claim that the application performs an operation if it does not.
- If information is unavailable, clearly say that it is not available
  from the current application context.
- Do not provide medical diagnosis or individual medical advice.
- Explain technical concepts clearly for both technical and
  non-technical users.
"""


# ---------------------------------------------------------
# Ask Gemini
# ---------------------------------------------------------

def ask_malaria_ai(user_question):

    if gemini_client is None:
        return (
            "The Gemini AI service is currently unavailable. "
            "Please check the Gemini API configuration."
        )

    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=user_question,
            config=types.GenerateContentConfig(
                system_instruction=APP_KNOWLEDGE
            )
        )

        return response.text

    except Exception as e:
        return (
            "I encountered an error while contacting "
            f"the Gemini AI service: {str(e)}"
        )
