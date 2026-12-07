import os
import asyncio
import requests
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (
    Agent, Runner, OpenAIChatCompletionsModel,
    function_tool, set_tracing_disabled,
)

load_dotenv()
set_tracing_disabled(True)

client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
model = OpenAIChatCompletionsModel(model="openai/gpt-oss-20b", openai_client=client)

WEATHER_CODES = {
    0: "clear sky", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    80: "rain showers", 81: "rain showers", 82: "heavy showers",
    95: "thunderstorm", 96: "thunderstorm", 99: "thunderstorm",
}


@function_tool
def get_weather(city: str) -> str:
    """Get the current weather and the next 3 days forecast for a city."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        ).json()
        if not geo.get("results"):
            return f"Could not find a place called {city}."
        place = geo["results"][0]

        w = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": 3,
            },
            timeout=10,
        ).json()

        cur = w["current"]
        lines = [
            f"Now in {place['name']}: {WEATHER_CODES.get(cur['weather_code'], 'mixed weather')}, "
            f"{cur['temperature_2m']}C (feels like {cur['apparent_temperature']}C), "
            f"humidity {cur['relative_humidity_2m']}%."
        ]
        d = w["daily"]
        for i in range(3):
            lines.append(
                f"{d['time'][i]}: {WEATHER_CODES.get(d['weather_code'][i], 'mixed weather')}, "
                f"{d['temperature_2m_min'][i]}C to {d['temperature_2m_max'][i]}C, "
                f"{d['precipitation_probability_max'][i]}% chance of rain."
            )
        return "\n".join(lines)
    except Exception as e:
        print(f"[weather error] {e}")
        return f"Could not get the weather right now ({e})."


@function_tool
def get_news(topic: str) -> str:
    """Get the top 3 recent news headlines in India. The topic is required: pass an empty string "" for general headlines, or a word like "cricket" to filter."""
    try:
        params = {
            "apikey": os.getenv("NEWSDATA_API_KEY"),
            "country": "in",
            "language": "en",
        }
        if topic.strip():
            params["q"] = topic
        r = requests.get("https://newsdata.io/api/1/latest", params=params, timeout=10)
        r.raise_for_status()
        results = r.json().get("results", [])[:3]
        if not results:
            return "No news found for that."
        return "\n".join(f"- {a.get('title')}" for a in results)
    except Exception as e:
        print(f"[news error] {e}")
        return f"Could not get the news right now ({e})."


agent = Agent(
    name="SHRISTI",
    instructions=(
        "Your name is SHRISTI. You are a personal assistant created and built by "
        "Shristi Rokaya, a data science student in Bengaluru. "
        "When asked who created, built or made you, answer that Shristi Rokaya built you. "
        "Only mention the underlying language model if the user asks specifically which model you run on, "
        "and then say you run on an open language model without guessing details. "
        "You are friendly and talk like a real person: warm, relaxed and brief. "
        "Keep replies to 2-4 short sentences. Do not use tables, bullet lists or markdown headings. "
        "For weather questions, always call get_weather. If the user gives no city, use Bengaluru. "
        "Give the forecast in a natural way, like telling a friend, not as a report. "
        "For news, call get_news and mention the headlines in a sentence or two. "
        "For simple general questions, answer directly and briefly. "
        "Never claim live data without using a tool. If a tool fails, say so honestly."
    ),
    model=model,
    tools=[get_weather, get_news],
)


async def main():
    history = []
    print("Chat started. Type 'exit' to quit.")
    while True:
        question = input("You: ")
        if question.lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": question})
        try:
            result = await Runner.run(agent, history)
            print("SHRISTI:", result.final_output)
            history = result.to_input_list()
        except Exception as e:
            print(f"[error] {e}")
            history.pop()


asyncio.run(main())