#!/usr/bin/env python3
"""
Demo 3: Agentic Flow with Autonomous Agents
=============================================
This demo shows an autonomous agent that can iterate multiple times,
maintaining state, making decisions, and working toward a goal.

Usage:
    python demo3_agentic_flow.py           # Interactive mode selection
    python demo3_agentic_flow.py --demo    # Run automated demo
    python demo3_agentic_flow.py --interactive  # Define your own goal
"""

import os
import sys
import json
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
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
# SIMULATED ENVIRONMENT - A simple task management system
# ============================================================================

@dataclass
class Task:
    id: int
    title: str
    description: str
    priority: str  # "high", "medium", "low"
    status: str    # "todo", "in_progress", "done"
    assigned_to: Optional[str] = None
    estimated_hours: float = 0.0


@dataclass
class AgentState:
    """Maintains the state of the agent across iterations."""
    tasks: dict = field(default_factory=dict)
    team_members: list = field(default_factory=list)
    completed_actions: list = field(default_factory=list)
    iteration: int = 0
    goal_achieved: bool = False
    
    def __post_init__(self):
        # Initialize with sample data
        self.team_members = ["Alice", "Bob", "Charlie", "Diana"]
        self.tasks = {
            1: Task(1, "Setup CI/CD Pipeline", "Configure GitHub Actions for automated testing", "high", "todo", estimated_hours=4),
            2: Task(2, "Database Migration", "Migrate from MySQL to PostgreSQL", "high", "todo", estimated_hours=8),
            3: Task(3, "Update Documentation", "Update API docs with new endpoints", "medium", "todo", estimated_hours=3),
            4: Task(4, "Performance Testing", "Run load tests on the API", "medium", "todo", estimated_hours=5),
            5: Task(5, "Security Audit", "Review auth system for vulnerabilities", "high", "todo", estimated_hours=6),
            6: Task(6, "Code Review Backlog", "Clear the pending PR reviews", "low", "todo", estimated_hours=2),
        }


# ============================================================================
# AGENT TOOLS
# ============================================================================

def list_tasks(state: AgentState, status_filter: str = None) -> dict:
    """List all tasks, optionally filtered by status."""
    tasks = list(state.tasks.values())
    if status_filter:
        tasks = [t for t in tasks if t.status == status_filter]
    
    return {
        "tasks": [
            {
                "id": t.id,
                "title": t.title,
                "priority": t.priority,
                "status": t.status,
                "assigned_to": t.assigned_to,
                "estimated_hours": t.estimated_hours,
            }
            for t in tasks
        ],
        "total_count": len(tasks),
    }


def assign_task(state: AgentState, task_id: int, assignee: str) -> dict:
    """Assign a task to a team member."""
    if task_id not in state.tasks:
        return {"success": False, "error": f"Task {task_id} not found"}
    
    if assignee not in state.team_members:
        return {"success": False, "error": f"Team member '{assignee}' not found. Available: {state.team_members}"}
    
    task = state.tasks[task_id]
    task.assigned_to = assignee
    state.completed_actions.append(f"Assigned '{task.title}' to {assignee}")
    
    return {
        "success": True,
        "message": f"Assigned task '{task.title}' to {assignee}",
        "task": {"id": task.id, "title": task.title, "assigned_to": assignee}
    }


def update_task_status(state: AgentState, task_id: int, new_status: str) -> dict:
    """Update the status of a task."""
    valid_statuses = ["todo", "in_progress", "done"]
    if new_status not in valid_statuses:
        return {"success": False, "error": f"Invalid status. Must be one of: {valid_statuses}"}
    
    if task_id not in state.tasks:
        return {"success": False, "error": f"Task {task_id} not found"}
    
    task = state.tasks[task_id]
    old_status = task.status
    task.status = new_status
    state.completed_actions.append(f"Changed '{task.title}' status from {old_status} to {new_status}")
    
    return {
        "success": True,
        "message": f"Updated task '{task.title}' status to {new_status}",
        "task": {"id": task.id, "title": task.title, "status": new_status}
    }


def get_team_workload(state: AgentState) -> dict:
    """Get the current workload for each team member."""
    workload = {member: {"tasks": [], "total_hours": 0} for member in state.team_members}
    
    for task in state.tasks.values():
        if task.assigned_to and task.status != "done":
            workload[task.assigned_to]["tasks"].append(task.title)
            workload[task.assigned_to]["total_hours"] += task.estimated_hours
    
    return {"workload": workload}


def analyze_priorities(state: AgentState) -> dict:
    """Analyze task priorities and provide recommendations."""
    high_priority_unassigned = [t for t in state.tasks.values() if t.priority == "high" and not t.assigned_to]
    overloaded = []
    
    workload = get_team_workload(state)["workload"]
    for member, data in workload.items():
        if data["total_hours"] > 10:
            overloaded.append({"member": member, "hours": data["total_hours"]})
    
    return {
        "high_priority_unassigned": [{"id": t.id, "title": t.title} for t in high_priority_unassigned],
        "overloaded_members": overloaded,
        "recommendation": "Focus on assigning high-priority tasks first, balance workload across team members"
    }


def mark_goal_complete(state: AgentState, summary: str) -> dict:
    """Mark the agent's goal as complete with a summary."""
    state.goal_achieved = True
    return {
        "success": True,
        "message": "Goal marked as complete",
        "summary": summary,
        "actions_taken": state.completed_actions,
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
# AGENT TOOLS DEFINITION
# ============================================================================

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "List all tasks in the system. Can filter by status (todo, in_progress, done).",
            "parameters": {
                "type": "object",
                "properties": {
                    "status_filter": {
                        "type": "string",
                        "enum": ["todo", "in_progress", "done"],
                        "description": "Optional filter to show only tasks with this status"
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "assign_task",
            "description": "Assign a task to a team member.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "integer",
                        "description": "The ID of the task to assign"
                    },
                    "assignee": {
                        "type": "string",
                        "description": "Name of the team member to assign the task to"
                    }
                },
                "required": ["task_id", "assignee"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "update_task_status",
            "description": "Update the status of a task (todo, in_progress, done).",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "integer",
                        "description": "The ID of the task to update"
                    },
                    "new_status": {
                        "type": "string",
                        "enum": ["todo", "in_progress", "done"],
                        "description": "The new status for the task"
                    }
                },
                "required": ["task_id", "new_status"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_team_workload",
            "description": "Get the current workload (assigned tasks and hours) for each team member.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_priorities",
            "description": "Analyze current task priorities and get recommendations for what to focus on.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "mark_goal_complete",
            "description": "Call this when you have completed your goal. Provide a summary of what was accomplished.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "A summary of what was accomplished and key decisions made"
                    }
                },
                "required": ["summary"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "take_note",
            "description": "Take notes and save them to a file in the project folder. Use this to record decisions, progress, observations, or anything worth remembering about the project.",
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
            "description": "Read all notes from the project notes file to see what has been recorded previously.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


def execute_agent_tool(state: AgentState, tool_name: str, arguments: dict) -> str:
    """Execute an agent tool and return the result."""
    tool_map = {
        "list_tasks": lambda args: list_tasks(state, args.get("status_filter")),
        "assign_task": lambda args: assign_task(state, args["task_id"], args["assignee"]),
        "update_task_status": lambda args: update_task_status(state, args["task_id"], args["new_status"]),
        "get_team_workload": lambda args: get_team_workload(state),
        "analyze_priorities": lambda args: analyze_priorities(state),
        "mark_goal_complete": lambda args: mark_goal_complete(state, args["summary"]),
        "take_note": lambda args: take_note(args["content"], args.get("action", "append"), args.get("title")),
        "read_notes": lambda args: read_notes(),
    }
    
    if tool_name not in tool_map:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    
    result = tool_map[tool_name](arguments)
    return json.dumps(result, indent=2)


# ============================================================================
# AUTONOMOUS AGENT
# ============================================================================

class AutonomousAgent:
    """
    An autonomous agent that works toward a goal through multiple iterations.
    """
    
    def __init__(self, client: OpenAI, goal: str, max_iterations: int = 10):
        self.client = client
        self.goal = goal
        self.max_iterations = max_iterations
        self.state = AgentState()
        self.model = os.getenv("MODEL_NAME", "gpt-4o-mini")
        self.messages = []
        
        # Initialize with system prompt
        self.messages.append({
            "role": "system",
            "content": f"""You are an autonomous project manager agent. Your goal is:

{goal}

You have access to a task management system with tools to:
- List and filter tasks
- Read the notes file to see what has been recorded previously.
- Assign tasks to team members (Alice, Bob, Charlie, Diana)
- Update task statuses
- Analyze workload and priorities
- Take notes to record decisions and progress
- Read previous notes

Work autonomously to achieve your goal. Think step by step:
1. First, understand the current state (list tasks, check workload)
2. Analyze what needs to be done
3. Take actions (assign tasks, update statuses)
4. Record important decisions in notes
5. Verify your actions were successful
6. When done, call mark_goal_complete with a summary

Be efficient but thorough. Make decisions based on:
- Task priorities (high priority first)
- Team workload balance
- Dependencies between tasks

Use take_note to record key decisions, rationale, and progress.
After each action, reflect on what you've done and what's next."""
        })
    
    def run(self) -> dict:
        """Run the agent until goal is achieved or max iterations reached."""
        print(f"\n🎯 AGENT GOAL: {self.goal}")
        print("=" * 60)
        
        # Initial user message to start the agent
        self.messages.append({
            "role": "user",
            "content": "Please begin working toward your goal. Start by understanding the current state of tasks and team."
        })
        
        while self.state.iteration < self.max_iterations and not self.state.goal_achieved:
            self.state.iteration += 1
            print(f"\n{'='*60}")
            print(f"📍 ITERATION {self.state.iteration}/{self.max_iterations}")
            print("=" * 60)
            
            # Get response from the model
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=AGENT_TOOLS,
                tool_choice="auto",
            )
            
            assistant_message = response.choices[0].message
            
            # Print the agent's thinking (if any)
            if assistant_message.content:
                print(f"\n🤔 Agent thinking: {assistant_message.content}")
            
            # Check for tool calls
            if assistant_message.tool_calls:
                print(f"\n🔧 Agent executing {len(assistant_message.tool_calls)} action(s):")
                
                self.messages.append(assistant_message)
                
                for tool_call in assistant_message.tool_calls:
                    tool_name = tool_call.function.name
                    arguments = json.loads(tool_call.function.arguments)
                    
                    print(f"   → {tool_name}({json.dumps(arguments)})")
                    
                    result = execute_agent_tool(self.state, tool_name, arguments)
                    result_preview = result[:200] + "..." if len(result) > 200 else result
                    print(f"   ← {result_preview}")
                    
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    })
            else:
                # No tool calls, add the message and ask to continue
                self.messages.append(assistant_message)
                self.messages.append({
                    "role": "user",
                    "content": "Continue with your next action, or call mark_goal_complete if you're done."
                })
        
        # Final summary
        print("\n" + "=" * 60)
        if self.state.goal_achieved:
            print("✅ GOAL ACHIEVED!")
        else:
            print("⚠️  Max iterations reached")
        print("=" * 60)
        
        print(f"\n📊 Summary:")
        print(f"   Iterations: {self.state.iteration}")
        print(f"   Actions taken: {len(self.state.completed_actions)}")
        for action in self.state.completed_actions:
            print(f"   • {action}")
        
        return {
            "goal_achieved": self.state.goal_achieved,
            "iterations": self.state.iteration,
            "actions": self.state.completed_actions,
        }


def show_current_state():
    """Show the initial state of tasks for reference."""
    state = AgentState()
    print("\n📋 Current Tasks:")
    print("-" * 60)
    for task in state.tasks.values():
        assigned = f"→ {task.assigned_to}" if task.assigned_to else "(unassigned)"
        print(f"   [{task.id}] {task.title}")
        print(f"       Priority: {task.priority} | Status: {task.status} | Hours: {task.estimated_hours} {assigned}")
    print("-" * 60)
    print(f"👥 Team Members: {', '.join(state.team_members)}")


def run_demo(client: OpenAI) -> None:
    """Run the automated demo."""
    # Define the agent's goal
    goal = """
    Organize the project tasks effectively:
    1. Review all current tasks and their priorities
    2. Assign all high-priority tasks to team members
    3. Balance the workload so no one has more than 10 hours of work
    4. Start (set to in_progress) at least 2 high-priority tasks
    5. Provide a summary of your decisions
    """
    
    # Create and run the autonomous agent
    agent = AutonomousAgent(
        client=client,
        goal=goal,
        max_iterations=10,
    )
    
    result = agent.run()
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)
    print(f"\nFinal Result: {'Success' if result['goal_achieved'] else 'Incomplete'}")
    print(f"Total Iterations: {result['iterations']}")


def interactive_mode(client: OpenAI) -> None:
    """Interactive mode - let user define the agent's goal."""
    print("\n" + "=" * 60)
    print("INTERACTIVE AGENTIC MODE")
    print("=" * 60)
    
    show_current_state()
    
    print("\n" + "=" * 60)
    print("Define a goal for the autonomous agent.")
    print("The agent will work autonomously to achieve it.")
    print("\nExample goals:")
    print('  • "Assign all tasks to team members, prioritizing high priority tasks"')
    print('  • "Start all high priority tasks and assign them to available team members"')
    print('  • "Balance workload across the team, no one should have more than 8 hours"')
    print('  • "Organize tasks and take notes on your decisions and rationale"')
    print("\nCommands: 'quit'/'exit' to end, 'state' to see tasks, 'notes' to view notes")
    print("=" * 60)
    
    while True:
        try:
            print("\n")
            goal = input("🎯 Enter goal for agent (or command): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break
        
        if not goal:
            continue
        
        if goal.lower() in ['quit', 'exit']:
            print("\nGoodbye!")
            break
        
        if goal.lower() == 'state':
            show_current_state()
            continue
        
        if goal.lower() == 'notes':
            # Show notes file directly
            result = read_notes()
            if result.get("exists"):
                print(f"\n📝 Notes file: {result['file']}")
                print("-" * 40)
                print(result['content'])
            else:
                print("\n📝 No notes file exists yet. The agent can create one.")
            continue
        
        try:
            # Ask for max iterations
            try:
                max_iter_input = input("Max iterations (default 10): ").strip()
                max_iterations = int(max_iter_input) if max_iter_input else 10
            except ValueError:
                max_iterations = 10
            
            # Create and run the agent with custom goal
            agent = AutonomousAgent(
                client=client,
                goal=goal,
                max_iterations=max_iterations,
            )
            
            result = agent.run()
            
            print(f"\n✨ Agent finished: {'Goal achieved!' if result['goal_achieved'] else 'Max iterations reached'}")
            
            # Ask if they want to continue with another goal
            print("\n" + "-" * 40)
            print("Note: State has been reset for the next goal.")
            
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    print("=" * 60)
    print("DEMO 3: AGENTIC FLOW WITH AUTONOMOUS AGENTS")
    print("=" * 60)
    
    client = create_client()
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    print(f"\n📍 Using model: {model}")
    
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
    print("  [1] Demo mode - Run with predefined goal")
    print("  [2] Interactive mode - Define your own goal")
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
