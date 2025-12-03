#!/usr/bin/env python3
"""
Demo 1: Basic Chat Completion
==============================
This demo shows how to use the OpenAI chat completion endpoint
with a simple conversation example.

Usage:
    python demo1_chat_completion.py           # Interactive mode selection
    python demo1_chat_completion.py --demo    # Run automated demo
    python demo1_chat_completion.py --interactive  # Start interactive chat
"""

import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()


def create_client() -> OpenAI:
    """Create and return an OpenAI client configured from environment variables."""
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )


def chat_completion_basic(client: OpenAI, user_message: str) -> str:
    """
    Send a simple message and get a response.
    
    Args:
        client: OpenAI client instance
        user_message: The user's message to send
        
    Returns:
        The assistant's response text
    """
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Be concise and informative."
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
        temperature=0.7,
        max_tokens=500,
    )
    
    return response.choices[0].message.content


def chat_completion_multi_turn(client: OpenAI) -> None:
    """
    Demonstrate a multi-turn conversation where context is maintained.
    """
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    
    # Conversation history
    messages = [
        {
            "role": "system",
            "content": "You are a helpful coding tutor. Explain concepts clearly and provide examples when helpful."
        }
    ]
    
    # Simulated multi-turn conversation
    conversation = [
        "What is a Python decorator?",
        "Can you show me a simple example?",
        "How would I use this to measure function execution time?",
    ]
    
    print("\n" + "=" * 60)
    print("MULTI-TURN CONVERSATION DEMO")
    print("=" * 60)
    
    for user_input in conversation:
        print(f"\n👤 User: {user_input}")
        
        # Add user message to history
        messages.append({"role": "user", "content": user_input})
        
        # Get response
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            max_tokens=500,
        )
        
        assistant_message = response.choices[0].message.content
        
        # Add assistant response to history (maintains context)
        messages.append({"role": "assistant", "content": assistant_message})
        
        print(f"\n🤖 Assistant: {assistant_message}")
        print("-" * 40)


def interactive_chat(client: OpenAI) -> None:
    """
    Interactive multi-turn chat session.
    """
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    
    print("\n" + "=" * 60)
    print("INTERACTIVE CHAT MODE")
    print("=" * 60)
    print("\nType your messages to chat with the assistant.")
    print("Commands: 'quit' or 'exit' to end, 'clear' to reset conversation")
    print("-" * 60)
    
    # Conversation history
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Be concise and informative."
        }
    ]
    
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
        
        if user_input.lower() == 'clear':
            messages = [messages[0]]  # Keep system message
            print("🔄 Conversation cleared.")
            continue
        
        # Add user message to history
        messages.append({"role": "user", "content": user_input})
        
        try:
            # Get response
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.7,
                max_tokens=500,
            )
            
            assistant_message = response.choices[0].message.content
            
            # Add assistant response to history
            messages.append({"role": "assistant", "content": assistant_message})
            
            print(f"\n🤖 Assistant: {assistant_message}")
        
        except Exception as e:
            print(f"\n❌ Error: {e}")
            # Remove the failed user message
            messages.pop()


def run_demo(client: OpenAI) -> None:
    """Run the automated demo."""
    print("=" * 60)
    print("DEMO 1: CHAT COMPLETION API")
    print("=" * 60)
    
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    print(f"\n📍 Using model: {model}")
    print(f"📍 Base URL: {os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')}")
    
    # Demo 1: Simple single message
    print("\n" + "-" * 40)
    print("SINGLE MESSAGE EXAMPLE")
    print("-" * 40)
    
    user_message = "Explain the concept of recursion in programming in 2-3 sentences."
    print(f"\n👤 User: {user_message}")
    
    response = chat_completion_basic(client, user_message)
    print(f"\n🤖 Assistant: {response}")
    
    # Demo 2: Multi-turn conversation
    chat_completion_multi_turn(client)
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)


def main():
    print("=" * 60)
    print("DEMO 1: CHAT COMPLETION API")
    print("=" * 60)
    
    # Create the client
    client = create_client()
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    print(f"\n📍 Using model: {model}")
    print(f"📍 Base URL: {os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')}")
    
    # Check command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == '--demo':
            run_demo(client)
            return
        elif sys.argv[1] == '--interactive':
            interactive_chat(client)
            return
    
    # Interactive mode selection
    print("\n" + "-" * 40)
    print("Select mode:")
    print("  [1] Demo mode - Run automated examples")
    print("  [2] Interactive mode - Chat freely")
    print("-" * 40)
    
    try:
        choice = input("\nEnter choice (1 or 2): ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n\nGoodbye!")
        return
    
    if choice == '1':
        run_demo(client)
    elif choice == '2':
        interactive_chat(client)
    else:
        print("Invalid choice. Running demo mode by default.")
        run_demo(client)


if __name__ == "__main__":
    main()
