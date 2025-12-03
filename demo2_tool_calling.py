#!/usr/bin/env python3
"""
Demo 2: Tool Calling (Function Calling)
========================================
This demo shows how to use the OpenAI tool calling feature
to let the LLM invoke functions/tools to accomplish tasks.

Usage:
    python demo2_tool_calling.py           # Interactive mode selection
    python demo2_tool_calling.py --demo    # Run automated demo
    python demo2_tool_calling.py --interactive  # Start interactive mode
"""

import os
import sys
import json
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Notes file path in the project folder
NOTES_FILE = Path(__file__).parent / "notes.txt"


def create_client() -> OpenAI:
    """Create and return an OpenAI client configured from environment variables."""
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )


# ============================================================================
# TOOL IMPLEMENTATIONS
# ============================================================================

def get_weather(location: str, unit: str = "celsius") -> dict:
    """
    Simulated weather API - returns mock weather data.
    In production, this would call a real weather API.
    """
    # Mock weather data
    weather_data = {
        "new york": {"temp": 22, "condition": "Partly Cloudy", "humidity": 65},
        "london": {"temp": 15, "condition": "Rainy", "humidity": 80},
        "tokyo": {"temp": 28, "condition": "Sunny", "humidity": 55},
        "paris": {"temp": 18, "condition": "Cloudy", "humidity": 70},
        "sydney": {"temp": 25, "condition": "Sunny", "humidity": 45},
    }
    
    location_lower = location.lower()
    data = weather_data.get(location_lower, {"temp": 20, "condition": "Unknown", "humidity": 50})
    
    temp = data["temp"]
    if unit == "fahrenheit":
        temp = (temp * 9/5) + 32
    
    return {
        "location": location,
        "temperature": temp,
        "unit": unit,
        "condition": data["condition"],
        "humidity": data["humidity"],
    }


def calculate_math(expression: str) -> dict:
    """
    Safely evaluate a mathematical expression.
    """
    # Only allow safe mathematical operations
    allowed_chars = set("0123456789+-*/().% ")
    if not all(c in allowed_chars for c in expression):
        return {"error": "Invalid characters in expression", "expression": expression}
    
    try:
        result = eval(expression)  # Safe because we validated input
        return {
            "expression": expression,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e), "expression": expression}


def get_current_datetime(timezone: str = "UTC") -> dict:
    """
    Get the current date and time.
    """
    now = datetime.now()
    return {
        "timezone": timezone,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "day_of_week": now.strftime("%A"),
        "timestamp": now.isoformat(),
    }


def search_products(query: str, max_results: int = 5, category: str = None) -> dict:
    """
    Simulated product search - returns mock product data.
    In production, this would query a real database or API.
    """
    # Mock product database
    products = [
        {"id": 1, "name": "Wireless Headphones", "price": 79.99, "category": "electronics", "rating": 4.5},
        {"id": 2, "name": "USB-C Hub", "price": 45.99, "category": "electronics", "rating": 4.2},
        {"id": 3, "name": "Mechanical Keyboard", "price": 129.99, "category": "electronics", "rating": 4.8},
        {"id": 4, "name": "Running Shoes", "price": 89.99, "category": "sports", "rating": 4.3},
        {"id": 5, "name": "Yoga Mat", "price": 29.99, "category": "sports", "rating": 4.6},
        {"id": 6, "name": "Coffee Maker", "price": 59.99, "category": "home", "rating": 4.1},
        {"id": 7, "name": "Desk Lamp", "price": 34.99, "category": "home", "rating": 4.4},
        {"id": 8, "name": "Bluetooth Speaker", "price": 49.99, "category": "electronics", "rating": 4.0},
    ]
    
    # Filter by category if specified
    if category:
        products = [p for p in products if p["category"] == category.lower()]
    
    # Simple keyword search
    query_lower = query.lower()
    results = [p for p in products if query_lower in p["name"].lower() or query_lower in p["category"]]
    
    # If no keyword match, return all (filtered by category)
    if not results:
        results = products
    
    return {
        "query": query,
        "category_filter": category,
        "results": results[:max_results],
        "total_found": len(results),
    }


def take_note(content: str, action: str = "append", title: str = None) -> dict:
    """
    Take notes in the project folder. Can create, append, or overwrite notes.
    
    Args:
        content: The note content to write
        action: "append" to add to existing notes, "overwrite" to replace all notes
        title: Optional title/heading for the note
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Format the note entry
    if title:
        note_entry = f"\n## {title}\n[{timestamp}]\n{content}\n"
    else:
        note_entry = f"\n[{timestamp}]\n{content}\n"
    
    try:
        if action == "overwrite":
            # Overwrite the file with new content
            header = f"# Project Notes\nCreated: {timestamp}\n"
            NOTES_FILE.write_text(header + note_entry)
            return {
                "success": True,
                "action": "overwrite",
                "message": "Notes file overwritten with new content",
                "file": str(NOTES_FILE),
            }
        else:
            # Append to existing file or create new one
            if NOTES_FILE.exists():
                with open(NOTES_FILE, "a") as f:
                    f.write(note_entry)
            else:
                header = f"# Project Notes\nCreated: {timestamp}\n"
                NOTES_FILE.write_text(header + note_entry)
            
            return {
                "success": True,
                "action": "append",
                "message": "Note added successfully",
                "file": str(NOTES_FILE),
            }
    except Exception as e:
        return {"success": False, "error": str(e)}


def read_notes() -> dict:
    """
    Read all notes from the project notes file.
    """
    try:
        if NOTES_FILE.exists():
            content = NOTES_FILE.read_text()
            return {
                "success": True,
                "file": str(NOTES_FILE),
                "content": content,
                "exists": True,
            }
        else:
            return {
                "success": True,
                "exists": False,
                "message": "No notes file exists yet. Use take_note to create one.",
            }
    except Exception as e:
        return {"success": False, "error": str(e)}


# ============================================================================
# TOOL DEFINITIONS FOR THE LLM
# ============================================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a specific location. Returns temperature, conditions, and humidity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name, e.g., 'New York', 'London', 'Tokyo'"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit preference"
                    }
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_math",
            "description": "Evaluate a mathematical expression. Supports basic operations: +, -, *, /, parentheses, and modulo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate, e.g., '(10 + 5) * 3'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date and time including the day of the week.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "The timezone to get the time for (currently only UTC is supported)"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search for products in the catalog. Returns matching products with name, price, and rating.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for finding products"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 5)"
                    },
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "sports", "home"],
                        "description": "Optional category filter"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "take_note",
            "description": "Take notes and save them to a file in the project folder. Use this to record important information, ideas, summaries, or anything worth remembering.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The note content to write"
                    },
                    "action": {
                        "type": "string",
                        "enum": ["append", "overwrite"],
                        "description": "Whether to append to existing notes or overwrite them (default: append)"
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional title or heading for this note"
                    }
                },
                "required": ["content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": "Read all notes from the project notes file to see what has been recorded.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]

# Map function names to actual functions
TOOL_FUNCTIONS = {
    "get_weather": get_weather,
    "calculate_math": calculate_math,
    "get_current_datetime": get_current_datetime,
    "search_products": search_products,
    "take_note": take_note,
    "read_notes": read_notes,
}


def execute_tool(tool_name: str, arguments: dict) -> str:
    """Execute a tool and return the result as a JSON string."""
    if tool_name not in TOOL_FUNCTIONS:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    
    func = TOOL_FUNCTIONS[tool_name]
    result = func(**arguments)
    return json.dumps(result, indent=2)


def run_with_tools(client: OpenAI, user_message: str) -> str:
    """
    Send a message to the LLM with tools available.
    Handles tool calls and returns the final response.
    """
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    
    messages = [
        {
            "role": "system",
            "content": """You are a helpful assistant with access to tools. 
Use the available tools when needed to answer user questions accurately.
When you use tools, explain what you're doing and interpret the results clearly."""
        },
        {"role": "user", "content": user_message}
    ]
    
    print(f"\n👤 User: {user_message}")
    print("-" * 40)
    
    # Initial call with tools
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",  # Let the model decide when to use tools
    )
    
    assistant_message = response.choices[0].message
    
    # Check if the model wants to use tools
    while assistant_message.tool_calls:
        print(f"\n🔧 Model is calling {len(assistant_message.tool_calls)} tool(s)...")
        
        # Add the assistant's message with tool calls to the conversation
        messages.append(assistant_message)
        
        # Execute each tool call
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            
            print(f"   → Calling: {tool_name}({json.dumps(arguments)})")
            
            # Execute the tool
            result = execute_tool(tool_name, arguments)
            print(f"   ← Result: {result[:100]}..." if len(result) > 100 else f"   ← Result: {result}")
            
            # Add the tool result to the conversation
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })
        
        # Get the next response (might include more tool calls or final answer)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        
        assistant_message = response.choices[0].message
    
    # Return the final text response
    return assistant_message.content


def run_demo(client: OpenAI) -> None:
    """Run the automated demo."""
    # Test queries that will trigger different tools
    test_queries = [
        "What's the weather like in Tokyo and London right now?",
        "What is (15 + 7) * 3 - 10?",
        "What day of the week is it today and what time is it?",
        "Find me some electronics products under $100 with good ratings",
        "I'm planning a trip to Paris. Check the weather there and take a note summarizing the trip planning with the weather info.",
        "Read my notes to see what I've recorded so far.",
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"TEST {i}/{len(test_queries)}")
        print("=" * 60)
        
        response = run_with_tools(client, query)
        print(f"\n🤖 Final Answer: {response}")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


def interactive_mode(client: OpenAI) -> None:
    """Interactive mode for tool calling."""
    print("\n" + "=" * 60)
    print("INTERACTIVE TOOL CALLING MODE")
    print("=" * 60)
    print("\nAsk questions that might use these tools:")
    print("  • get_weather - Weather for cities (New York, London, Tokyo, Paris, Sydney)")
    print("  • calculate_math - Math expressions like '(10 + 5) * 3'")
    print("  • get_current_datetime - Current date/time")
    print("  • search_products - Search products (electronics, sports, home)")
    print("  • take_note - Save notes to the project folder")
    print("  • read_notes - Read saved notes")
    print("\nCommands: 'quit' or 'exit' to end, 'notes' to view notes file")
    print("-" * 60)
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit']:
            print("\nGoodbye!")
            break
        
        if user_input.lower() == 'notes':
            # Show notes file directly
            result = read_notes()
            if result.get("exists"):
                print(f"\n📝 Notes file: {result['file']}")
                print("-" * 40)
                print(result['content'])
            else:
                print("\n📝 No notes file exists yet.")
            continue
        
        try:
            response = run_with_tools(client, user_input)
            print(f"\n🤖 Final Answer: {response}")
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    print("=" * 60)
    print("DEMO 2: TOOL CALLING (FUNCTION CALLING)")
    print("=" * 60)
    
    client = create_client()
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    print(f"\n📍 Using model: {model}")
    print(f"📍 Available tools: {', '.join(TOOL_FUNCTIONS.keys())}")
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--demo':
            run_demo(client)
            return
        elif sys.argv[1] == '--interactive':
            interactive_mode(client)
            return
    
    # Interactive mode selection
    print("\n" + "-" * 40)
    print("Select mode:")
    print("  [1] Demo mode - Run automated examples")
    print("  [2] Interactive mode - Ask your own questions")
    print("-" * 40)
    
    try:
        choice = input("\nEnter choice (1 or 2): ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n\nGoodbye!")
        return
    
    if choice == '1':
        run_demo(client)
    elif choice == '2':
        interactive_mode(client)
    else:
        print("Invalid choice. Running demo mode by default.")
        run_demo(client)


if __name__ == "__main__":
    main()
