# LLMs as Operating Systems: Agent Memory

This repository contains my personal notes, projects, and code from the course **[LLMs as Operating Systems: Agent Memory](https://www.deeplearning.ai/short-courses/llms-as-operating-systems-agent-memory/)** offered by **[DeepLearning.AI](https://www.deeplearning.ai/)** in collaboration with **[Letta](https://www.letta.com/)**.

## Introduction: The Memory Problem

This course explores one of the most significant challenges in modern large language models: memory.

An LLM, by default, is a stateless "brain in a jar." It only knows what you tell it right now, within its limited context window. This is like having a conversation with someone who is brilliant but has severe short-term memory loss. They can only remember the last few sentences you've said.

This limitation is a critical bottleneck. It costs more and slows down processing to use models with larger context windows, and even the largest windows (like 1 million tokens) are finite. To build truly intelligent, persistent, and useful agents, we must solve this problem.

Managing this "context" is the core of agent memory. This course teaches how to build systems that intelligently move information between the LLM's limited, fast "working memory" (the context window) and a persistent, searchable "long-term memory" (a database).

This includes:

Control Conversation Memory: As conversations grow, automatically summarize and move older parts to a searchable database, restoring them only when relevant.

Persist and Edit Facts: Allow an agent to remember and edit key facts like names, user preferences, and dates (e.g., "My name is Bob," "My favorite color is blue," "From now on, call me 'Captain'").

Track Tasks: Enable an agent to manage complex, multi-step tasks (like research or coding) by keeping track of its plan, what it has done, and what's next, swapping relevant information in and out of context as needed.

By the end of this course, we will have the skills to build LLM applications that leverage virtual context, effectively giving our agents a near-infinite memory and the advanced reasoning capabilities that come with it.

## Course Topics

Here are my detailed notes on the core concepts covered in the course.

<details>
<summary><strong>1. Editable Memory</strong></summary>

The concept of "Editable Memory" marks a fundamental shift from viewing LLMs as simple, stateless text-in, text-out processors to treating them as stateful, dynamic agents. At its core, an LLM's only native memory is its context window. Anything outside that window is gone forever. "Editable Memory" is the set of techniques and architectures we build around the LLM to give it a persistent, modifiable, and structured "brain" that lives outside this limited context.

The Problem: Statelessness and Context Limits

Imagine you're trying to use an LLM as a personal assistant.

You: "Hi, my name is Alex, and I'm allergic to peanuts."

LLM: "Hello, Alex! Noted. How can I help you?"

You: "What are some good dinner recipes?"

LLM: "How about a Spicy Peanut Noodle Salad?"

This failure occurs because the LLM has no persistent memory. Once the initial conversation about the allergy scrolls out of the context window, it's gone. The LLM can't know what it knew before.

This problem extends beyond simple facts:

Preferences: "I prefer Python for coding projects."

Goals: "I'm trying to learn Spanish."

Tasks: "We are currently on step 3 of a 7-step research plan."

Corrections: "You made a mistake earlier. The capital of Australia is Canberra, not Sydney."

Without editable memory, the user must re-instruct the LLM constantly.

The Solution: Memory as a Tool

The solution is to give the LLM "tools" that allow it to read from and write to an external database. This database becomes its long-term memory. The "editable" part is crucial: this isn't just a growing log of chat history (like a vector store of all past messages). It's a structured, curated set of facts that can be explicitly created, read, updated, and deleted (CRUD).

This is implemented using tool-calling (also known as function-calling) and multi-step reasoning.

Here's the flow:

Recognition (LLM): The user says something that implies a memory operation.

User: "From now on, please call me Dr. Strange."

The LLM, guided by its system prompt, recognizes this as a request to update a fact about the user's name.

Reasoning (LLM): The LLM reasons, "The user's current name in my memory is 'Alex'. They want to change it. I should use the edit_memory tool."

Tool Call (LLM): The LLM's output isn't a message to the user, but a JSON object requesting a function call.
```json
{
  "tool_call": "edit_memory",
  "arguments": {
    "key": "user_name",
    "value": "Dr. Strange"
  }
}
```

Execution (Agent Framework): Our "agent" (the code wrapping the LLM) intercepts this. It parses the JSON and executes the actual Python function:
```python
# In our agent's code
def edit_memory(key, value):
  database.save(key, value)
  return f"Successfully updated {key} to {value}."
```

Observation (Agent Framework): The agent takes the output of the function and passes it back to the LLM.

Tool Output: "Successfully updated user_name to Dr. Strange."

Response (LLM): The LLM receives this confirmation and can now formulate a natural-sounding response to the user.

LLM: "Understood, Dr. Strange. I'll be sure to call you that from now on."

Building It From Scratch

As the course demonstrates, we can build this system from the ground up.

Define a Memory Store: This could be as simple as a local JSON file or a Python dictionary for basic examples. In a real application, it would be a proper database (like SQLite, PostgreSQL, or a Key-Value store like Redis) to ensure persistence.

Define Memory Tools: Create Python functions like read_memory(key), write_memory(key, value), and delete_memory(key).

Craft the System Prompt: This is the most critical piece. The system prompt must "teach" the LLM how to be an agent. It needs to contain:

The Persona: "You are a helpful assistant."

The Rules: "You have access to a memory store to remember user facts and preferences."

The Tools (Schema): A description of the read_memory and write_memory functions, their arguments, and what they do. This is often formatted in a specific way (like JSON Schema) that the model is trained to understand.

The Mandate: "When the user provides a new fact (like their name, a preference, or a goal), you must use the write_memory tool to save it. When you formulate a response, you must first use read_memory to see if you have any relevant information about the user."

Create the "Agent Loop": This is the code that:
a. Gets the user's message.
b. Fetches the current memory state (e.g., read_memory("user_name")).
c. Injects the memory into the context (e.g., in the system prompt: "Current user name: 'Alex'").
d. Sends the user message + memory-filled prompt to the LLM.
e. Receives the LLM's response.
f. Checks if it's a tool call or a final message.
g. If it's a tool call, execute it (which might change the memory store), and go back to step c (re-run the loop with the new memory state).
h. If it's a final message, send it to the user.

This "from scratch" approach highlights the power of multi-step reasoning. A single user query ("Please call me Dr. Strange") triggers a complex, multi-step chain of internal LLM thoughts, tool calls, and state modifications before a final answer is produced. This is the foundation of building agents that don't just talk, but act and remember.

</details>

<details>
<summary><strong>2. Understanding MemGPT</strong></summary>

"MemGPT" is one of the most important papers and concepts in agent memory. The easiest way to understand it is with an analogy.

The Analogy: The Brilliant Chef with a Tiny Cutting Board

Imagine an LLM is a world-class chef. This chef is incredibly talented and fast (they can chop, cook, and plate a dish in seconds). But they have one major flaw: a terrible short-term memory and a tiny workspace.

The Chef: The Large Language Model (e.g., GPT-4).

The Cutting Board: The LLM's Context Window.

The chef can only work with ingredients that are physically on their tiny cutting board. If an ingredient isn't on the board, it doesn't exist.

The Problem:
A user asks the chef to make a complex 12-course banquet.

The chef starts by putting the ingredients for the first course (the salad) on the board.

They finish the salad. Now it's time for the soup.

To make room, they have to throw away all the salad ingredients (lettuce, tomatoes) to put the soup ingredients (broth, carrots) on the board.

A-ha! The user says, "Wait, my aunt is allergic to tomatoes. Did you use any in the salad?"

The chef looks at their cutting board. They see broth and carrots. They have no memory of the salad ingredients because they've been thrown away.

The chef replies, "I don't see any tomatoes." This is a critical failure.

This is exactly how standard LLMs work. The "salad ingredients" are the early parts of your conversation. To make room for new messages, the old ones are pushed out of the context window ("thrown away").

The MemGPT Solution: A Smart Kitchen with a Kitchen Assistant

MemGPT solves this by building a "smart kitchen" around the chef. It introduces two new things:

The Pantry (Archival Memory): A massive, organized, searchable storage area. This is a vector database.

The Notepad (Core Memory): A small sticky note taped directly to the cutting board. This is a special, protected part of the context window.

The Kitchen Assistant (MemGPT Controller): A process that manages the chef, the cutting board, the notepad, and the pantry.

Now, let's replay the scenario:

Scene 1: The Allergy

User: "Hi, I'm cooking for my aunt. She is allergic to tomatoes."

Chef (LLM): Sees this.

Kitchen Assistant (MemGPT): "Whoa, an allergy! That's critical information."

The Assistant writes this on the notepad (Core Memory).

The Notepad now reads: {"user_facts": "aunt is allergic to tomatoes"}.

This notepad stays on the cutting board at all times.

Scene 2: The Salad

The chef works on the salad. The cutting board is full of lettuce, cucumbers, etc.

When the salad is done, the Kitchen Assistant doesn't just throw away the ingredients. It files them away in the pantry.

It creates a "box," labels it "Salad Ingredients (Timestamp: 10:30 AM)," and puts it in the Pantry (Archival Memory).

Scene 3: The Soup

The cutting board is now full of soup ingredients (broth, carrots).

User: "Wait, my aunt is allergic to tomatoes. Did you use any in the salad?"

Chef (LLM):

Looks at their cutting board. Sees broth and carrots.

Looks at their Notepad (Core Memory). Sees the note: {"user_facts": "aunt is allergic to tomatoes"}.

The Chef thinks, "Aha! The user is asking about the salad, and I know tomatoes are a critical allergy risk. The salad ingredients aren't on my board. I need to ask my assistant to check the pantry."

Chef (to Assistant): "Call archival_memory_search(query='salad ingredients')."

Kitchen Assistant:

Goes to the pantry.

Searches for "salad ingredients."

Finds the box labeled "Salad Ingredients (Timestamp: 10:30 AM)."

The assistant reads the contents (lettuce, cucumber, etc.) and puts them on the cutting board for the chef to see.

Chef (LLM):

Looks at the newly fetched salad ingredients.

"I see lettuce and cucumber. I do not see any tomatoes."

To User: "I've checked my records. The salad contained lettuce and cucumber, but no tomatoes. It is safe for your aunt."

Turning the Analogy into Technical Concepts

This is the magic of MemGPT. It's an "OS for LLMs" that manages "virtual memory."

Main Memory / In-Context (The Cutting Board): This is the actual prompt (the context window) sent to the LLM. It's fast but small.

External Memory / Out-of-Context (The Pantry): This is a vector database (e.g., ChromaDB, Pinecone). It's "infinitely" large but "slower" to access (it requires a search tool call).

Core Memory (The Notepad): This is a special, structured section at the top of the system prompt. It's designed to hold critical, editable facts that the LLM should always know. It's part of the main memory, but it's managed by special tools.

Example Core Memory:
```markdown
--- Core Memory ---
Persona: You are a helpful assistant.
User Facts: The user's aunt is allergic to tomatoes.
Current Task: Making a 12-course banquet.
---
```

The MemGPT Controller (The Kitchen Assistant): This is the code (like the Letta framework) that:

Constructs the Prompt: It builds the actual text sent to the LLM by combining the Core Memory, recent messages, and the results from any Pantry (Archival) searches.

Provides Tools: It gives the LLM tools like core_memory.edit(), archival_memory.search(), and archival_memory.insert().

Manages Context Overflow: This is the most brilliant part. When the cutting board (context window) gets too full, the LLM itself can decide what to do. It can say:

"This conversation about the salad is done. It's not critical, but I should save it just in case."

Tool Call: archival_memory.insert("Salad Conversation", "...")

This is the LLM managing its own memory, just like an OS pages memory from RAM to a hard drive. This is called self-editing memory.

In summary: MemGPT provides a two-tier memory system (a small, fast "core" memory in-context and a large, slow "archival" memory out-of-context). It gives the LLM tools to manage this memory itself, allowing it to reason over time, learn from past interactions, and overcome the limitations of the finite context window.

</details>

<details>
<summary><strong>3. Building Agents with Memory (Using Letta)</strong></summary>

Understanding the theory of editable memory and MemGPT is the first step. The next is building it. This is where a framework like Letta comes in. Letta is an open-source framework that implements these advanced memory concepts, providing the "plumbing" so we can focus on building our agent's "brain" and "personality."

Building an agent with memory using Letta involves a few key steps:

1. Defining the Agent's State

The "agent state" is the complete snapshot of the agent at any given time. In the Letta framework, this state is comprised of three main components, just like in our MemGPT analogy:

Core Memory: The "notepad." This is a structured (e.g., JSON) block of critical information. We define its schema. For example, a research agent's core memory schema might be:
```json
{
  "main_goal": null,
  "current_task": null,
  "key_findings": [],
  "user_persona": "A professional researcher"
}
```

Tools: The "abilities" we give the agent. Letta provides the memory-management tools (core_memory.edit, archival.search, etc.) out of the box. We add our own custom tools for external actions, like Google Search(query) or run_python_code(code).

Messages: The conversation history. Letta automatically manages this, moving older messages from the "cutting board" (context window) to the "pantry" (archival memory) as needed.

2. Creating the Agent

With Letta, you instantiate an agent by giving it these components.
```python
# (Conceptual code based on the course description)
from letta import Agent, CoreMemory
from my_tools import google_search

# 1. Define the core memory schema
core_memory = CoreMemory(
    schema={
        "main_goal": "The primary research objective.",
        "key_findings": "A list of critical facts found so far."
    },
    initial_content={
        "main_goal": "No goal set.",
        "key_findings": []
    }
)

# 2. Define the system prompt
system_prompt = """
You are a world-class research agent.
Your goal is to assist the user by breaking down complex research questions,
searching the web, and synthesizing your findings.
You MUST use your core memory to track the main goal and store key findings.
"""

# 3. Create the agent instance
research_agent = Agent(
    system_prompt=system_prompt,
    core_memory=core_memory,
    tools=[google_search] # Letta adds its own memory tools automatically
)
```

3. The "Agent Loop" in Action (Multi-Step Reasoning)

When we build "from scratch," we have to write the agent loop ourselves. A framework like Letta is the loop. When we send a message to the research_agent, it automatically performs the multi-step reasoning process.

User: "Please research the impact of AI on a 4-day work week."

This single send_message() call triggers a complex internal process:

Run 1 (Reasoning):

Agent (LLM) sees: "User has a new research goal."

Agent thinks: "My core memory main_goal is 'No goal set'. I must update it. I also need to start the research. I'll update my memory first."

Tool Call: core_memory.edit(key="main_goal", value="Research impact of AI on a 4-day work week")

Run 2 (Reasoning):

Agent (LLM) sees: The result of the first tool call ("Successfully updated main_goal...").

Agent thinks: "Great, the goal is set. Now I need to break this down. My first step is to search for general information."

Tool Call: Google Search(query="AI impact on 4-day work week pros and cons")

Run 3 (Reasoning):

Agent (LLM) sees: A list of search results from Google.

Agent thinks: "These are good results. I'll pick the top 3 and synthesize them. I found a key fact: 'AI can automate 30% of administrative tasks, making a 4-day week more feasible.' This is a key_finding."

Tool Call: core_memory.edit_list_append(key="key_findings", value="AI automation (30% of tasks) supports 4-day week feasibility.")

Run 4 (Response):

Agent (LLM) sees: The result of the memory update ("Successfully appended to key_findings...").

Agent thinks: "I have updated my memory with the first finding. Now I can report my progress to the user."

Final Message: "I've begun the research on AI's impact on the 4-day work week. My first finding is that AI automation can make the transition more feasible by handling administrative tasks. I will continue by searching for case studies."

This entire chain—four separate LLM calls with three tool executions—was triggered by a single user message. This is the power of a memory-enabled agent framework.

4. Interacting with Memory

The course shows how we, the developer, can also interact with the agent's memory directly. This is crucial for debugging, testing, and pre-loading the agent.

Editing Core Memory: We can directly edit the agent's "notepad."
```python
# Pre-load the agent with a persona
research_agent.core_memory.edit(
    key="user_persona",
    value="A high-school student"
)
```

Now, the agent will automatically adjust its language and the complexity of its answers to be suitable for a high-school student, because that fact is permanently on its "notepad."

Building Archival Memory: We can "pre-feed" the agent with documents.
```python
research_agent.archival_memory.insert(
    content="... (text of a 50-page PDF on labor economics) ...",
    source="labor_economics_report_2024.pdf"
)
```

Now, when the agent searches its memory, it can pull facts from this PDF before it even tries to search Google. We have given it a private, curated knowledge base.

Letta provides the robust, pre-built components (the "smart kitchen") that allow us to construct sophisticated, stateful agents that learn, adapt, and remember.

</details>

<details>
<summary><strong>4. Programming Agent Memory</strong></summary>

"Programming" agent memory goes a step beyond just using it. It means actively designing, structuring, and customizing the agent's memory systems to optimize for a specific task. This is like the difference between a generic kitchen pantry and a custom-designed, Michelin-star kitchen's mise en place.

This topic dives into the implementation of memory, particularly Core Memory, and how its design directly influences the agent's reasoning.

1. Core Memory as a "Block" System

The course (and Letta) introduces the idea of Core Memory not as a single, monolithic text blob, but as a system of "blocks." This is a powerful design pattern.
A "block" is a logical, structured (JSON-like) piece of the agent's most critical, in-context information.

Persona Block: Contains the agent's system prompt and personality.
{"role": "You are a helpful assistant", "personality": "witty and concise"}

User Facts Block: Contains facts about the user.
{"name": "Jane", "preferences": ["likes_short_answers", "topic_finance"]}

Task Block: Contains the agent's current objective and state.
{"status": "in_progress", "goal": "Write a blog post", "step": "2_drafting_outline"}

These blocks are literally concatenated and placed inside the system prompt that is fed to the LLM on every single turn.

Why is this "programming"?
Because we design the schema for these blocks. By defining a Task Block with a status and step field, we are programming the agent to think in terms of a stateful task list. The LLM, seeing this structure, will naturally learn to update step from "2_drafting_outline" to "3_writing_introduction" using its memory tools. We are giving its "thoughts" a structure to follow.

2. Customizing with Memory Tools

Once we have a custom Core Memory schema, we must "program" the tools to interact with it. The agent doesn't just get a generic edit_memory tool. It gets specific tools that map to its memory structure.

set_task(goal_description): A tool that only writes to the Task Block.

complete_step(step_number, summary_of_work): A tool that updates the Task Block's step field and appends the summary to a work_log in Archival Memory.

add_user_preference(preference): A tool that only appends to the preferences list within the User Facts Block.

By creating these specialized tools, we constrain the agent's behavior and make it far more reliable. Instead of the LLM having to "guess" how to update a complex JSON, it can just call a simple, purpose-built function like complete_step(2). This makes the agent's multi-step reasoning more robust and less prone to errors or "hallucinating" its own state.

3. Example: Programming a "Meeting Assistant" Agent

Let's design a custom memory for an agent that joins a meeting.
Core Memory Schema:
```python
{
  "meeting_info": {
    "topic": null,
    "attendees": []
  },
  "live_transcript_summary": "No summary yet.",
  "action_items": [],
  "key_decisions": []
}
```

Custom Memory Tools:

start_meeting(topic, attendees_list): Populates the meeting_info block.

update_live_summary(new_chunk_summary): Replaces the live_transcript_summary block. This is a "scratchpad" for the LLM to keep a running summary in context.

add_action_item(owner_name, task_description): Appends to the action_items list.

log_key_decision(decision_text): Appends to the key_decisions list.

How it works:

Developer: meeting_agent.start_meeting("Q3 Planning", ["Alice", "Bob"]).

System: A live-transcription service feeds chunks of text to the agent.

Agent (LLM): Self-calls update_live_summary(...) every few minutes to keep its own "working notes" (the live_transcript_summary block) fresh and in context.

Agent (LLM): Hears "Bob: I'll take charge of the budget report."

Agent (LLM): Thinks, "That is an action item."

Agent (LLM): Calls add_action_item(owner_name="Bob", task_description="Prepare budget report").

Meeting ends: The developer (or user) asks, "Summarize the meeting."

Agent (LLM): Looks at its own Core Memory, which now contains all the action items and key decisions it has been tracking, and generates a perfect summary.

This is "programming memory." We designed a system that enables the agent to perform a complex, stateful task reliably by giving it a custom-structured memory and a specific set of tools to manipulate it.

4. Streaming Reasoning Steps

This is a critical part of using a programmed agent. A complex task, like the research example, might take 5-10 "thinking" steps (LLM call -> tool call -> LLM call...). This can feel slow to a user who is just staring at a loading icon.

The Solution: Stream the intermediate steps (the agent's reasoning) to the user.
Instead of response = agent.send_message(...), the implementation is closer to:
```python
# Conceptual code
for step in agent.stream_message("Research AI's impact..."):
    if step.type == "thought":
        print_to_ui(f"Thinking: {step.content}")
    elif step.type == "tool_call":
        print_to_ui(f"Accessing tool: {step.tool_name}({step.args})")
    elif step.type == "final_message":
        print_to_ui(f"Agent: {step.content}")
```

The User Interface would look like this:

Thinking: Okay, I need to research "AI impact on 4-day work week."

Accessing tool: core_memory.edit(key="main_goal", ...)

Thinking: Goal updated. Now I'll search the web.

Accessing tool: Google Search(query="AI impact on 4-day work week pros and cons")

Thinking: I've found a good article. I'll save the key finding.

Accessing tool: core_memory.edit_list_append(key="key_findings", ...)

Agent: I've begun the research...

This gives the user full transparency into the agent's "mind," making the application feel more interactive, powerful, and trustworthy. It's the difference between a "black box" and a transparent "glass box."

</details>

<details>
<summary><strong>5. Agentic RAG and External Memory</strong></summary>

This topic combines the concepts of memory-driven agents with Retrieval-Augmented Generation (RAG) to create something far more powerful than either component alone.

First, let's define External Memory. In the MemGPT/Letta architecture, "External Memory" is simply another name for Archival Memory (our "pantry"). It's the "out-of-context" knowledge base, which is almost always a vector database.

Now let's compare standard RAG with Agentic RAG.

Standard RAG: The "Dumb" Retriever

Standard RAG is a "one-shot" process. It's a "dumb" (but effective) retriever.

User: "What are the pros and cons of MemGPT?"

RAG System:
a. Takes the entire user query "What are the pros and cons of MemGPT?".
b. Turns it into a vector.
c. Searches the vector DB for the most similar-looking documents.
d. Grabs the top 3 documents.
e. Stuffs those documents into the context window.
f. Prompts the LLM: "Using the following documents, answer the user's question: [Doc 1] [Doc 2] [Doc 3] ... Question: What are the pros and cons of MemGPT?"

LLM: Synthesizes an answer based only on those 3 documents.

The Problem: What if the best information isn't in one document? What if the "pros" are in a tech blog and the "cons" are in an academic paper? Standard RAG might find one but not the other. It gets one "shot" at retrieval, and it's stuck with what it finds.

Agentic RAG: The "Smart" Researcher

An agent with memory (like one built with Letta) doesn't just do a "one-shot" retrieval. It performs an iterative, multi-step, intelligent retrieval process. It is the "smart researcher."

Let's use the same query.

User: "What are the pros and cons of MemGPT?"

Agentic RAG System (The Agent):

Step 1 (Reasoning & Planning):

Agent (LLM) thinks: "The user wants 'pros' and 'cons'. This is a comparison. I should not search for this all at once. I will execute a plan:

First, search for what MemGPT is.

Second, search for its 'pros'.

Third, search for its 'cons'.

Finally, synthesize all findings into a single answer."

Step 2 (Tool Call 1):

Agent thinks: "Executing step 1."

Tool Call: archival_memory.search(query="What is MemGPT?")

(The agent gets results, which are added to its context window)

Step 3 (Tool Call 2):

Agent thinks: "Okay, I have a good definition. Now for step 2."

Tool Call: archival_memory.search(query="advantages and pros of MemGPT")

(More results are added to the context window)

Step 4 (Tool Call 3):

Agent thinks: "I have the pros. Now for step 3."

Tool Call: archival_memory.search(query="disadvantages and cons of MemGPT")

(Even more results are added to the context)

Step 5 (Synthesize & Respond):

Agent thinks: "My context window (cutting board) is now full of high-quality, targeted information on the definition, the pros, and the cons from multiple different sources. I have everything I need to answer the user's question."

Final Message: "I've conducted a search on MemGPT. Here's a breakdown of its pros and cons: Pros: ... Cons: ..."

The "Agentic" Difference is Reasoning

The key differences are:

Iterative Retrieval: The agent can call the search tool as many times as it needs, refining its query each time.

Self-Correction: If the first search (search("MemGPT pros and cons")) returned bad results, the agent could recognize this and try a different query ("MemGPT advantages"). Standard RAG cannot do this.

Synthesizes from Multiple Queries: The agent builds a "dossier" of information in its context from multiple search calls before answering. Standard RAG only uses the results from one search.

External Memory as a "Learned" Knowledge Base

This is the final, most advanced piece. An Agentic RAG system can also write to its external memory. This means it can learn.

Let's extend our example.

Step 6 (Learn):

Agent thinks: "That was an excellent summary I just wrote. This is a common question. I should save my own answer to my External Memory so I can find it faster next time."

Tool Call: `archival_memory.insert(content="Summary of MemGPT Pros/Cons: [the answer it just wrote]", source="self_generated_summary")`

Now, watch what happens next time:

Another User (or the same user next week): "What are the pros and cons of MemGPT?"

Agentic RAG System:

Step 1 (Reasoning): "I need to find pros and cons. I will search my own memory first."

Step 2 (Tool Call 1):

Tool Call: `archival_memory.search(query="MemGPT pros and cons")`

Result: The agent finds its own summary from the previous conversation!

Step 3 (Respond):

Agent thinks: "Perfect. I have a high-quality, pre-compiled answer right here."

Final Message: "Here's a summary of MemGPT's pros and cons: [the summary it saved last week]."

The agent has now reduced a 5-step research process to a 1-step retrieval. It has learned. This is the true power of combining agents, editable memory, and RAG: you create a system that not only retrieves information but curates, synthesizes, and learns from its own operations.

</details>

<details>
<summary><strong>6. Multi-agent Orchestration</strong></summary>

Multi-agent Orchestration is the practice of building complex systems not with one "super-agent," but with a team of smaller, specialized agents that collaborate to achieve a goal.

This is the "microservices" approach to agent design. Instead of building one massive, monolithic "God-Mode" LLM that tries to be a researcher, a coder, a project manager, and a critic all at once, you build four separate agents and teach them how to work together.

Why? Specialization.

A CoderAgent can have a system prompt, tools (run_python_code, lint_code), and memory (archival memory filled with a specific codebase) all dedicated to just writing code.

A ResearchAgent can have tools like Google Search and a core memory designed for tracking findings.

A ProjectManagerAgent can have tools like assign_task and check_status.

This makes each agent cheaper, faster, and vastly more reliable and accurate at its specific task.

The challenge is "orchestration": How do they talk to each other? The course covers two primary methods.

1. Orchestration via Messaging

This is the most intuitive model, similar to a team of humans using Slack. One agent (usually a "manager" or "orchestrator" agent) directs the others by sending them messages.

Example: Building a "Weather" App
User: "Build me a simple web app that shows the weather in my city."

User -> ProjectManagerAgent: "Build me a simple web app that shows the weather in my city."

ProjectManagerAgent (thinks): "This is a complex task. I need two specialists: a BackendAgent to get the weather data and a FrontendAgent to build the UI."

ProjectManagerAgent -> BackendAgent:

"Task: Create a simple API endpoint /get-weather?city=....

Requirements: It must call a public weather API (find one yourself) and return JSON: {'city': '...', 'temp': '...', 'conditions': '...'}.

Action: Send me the Python (FastAPI) code when you are done."

ProjectManagerAgent -> FrontendAgent:

"Task: Build an HTML/JS/CSS single-page app.

Requirements: It must have one input box for a city name and a 'submit' button. It will call a local API at /get-weather and display the results.

Action: Send me the index.html file when you are done."

BackendAgent (works...):

(Self-calls Google Search("free weather api"), writes Python code, self-calls lint_code(...))

BackendAgent -> ProjectManagerAgent: "Task complete. Here is the main.py code: ... (FastAPI code) ..."

FrontendAgent (works...):

(Writes HTML/JS/CSS, self-calls validate_html(...))

FrontendAgent -> ProjectManagerAgent: "Task complete. Here is the index.html code: ... (HTML/JS code) ..."

ProjectManagerAgent (thinks): "I have both pieces."

ProjectManagerAgent -> User: "The app is complete. Here is the backend code (main.py) and the frontend code (index.html)."

This is a hierarchical and asynchronous workflow. The ProjectManagerAgent acts as the central hub, dispatching tasks and collecting results.

2. Orchestration via Shared Memory

Messaging is great, but it can be slow. The FrontendAgent had to wait for the BackendAgent to finish. What if they could work in parallel from a "shared whiteboard"?

This is Orchestration via Shared Memory Blocks, a key concept from Letta.

Instead of sending messages, agents read from and write to a common, persistent memory block. This is like a team of developers all working in the same GitHub repository.

Example: Same "Weather" App

ProjectManagerAgent creates a new SharedMemory block (like a shared JSON file in the cloud) and seeds it with the plan.
Shared "Project" Block:
```json
{
  "main_goal": "Build a weather app",
  "api_contract": null,
  "backend_code": null,
  "frontend_code": null,
  "status": "pending"
}
```

The ProjectManagerAgent "wakes up" both the BackendAgent and FrontendAgent and tells them both: "Watch this 'Project' block."

BackendAgent (wakes up):

Reads block: Sees api_contract is null.

Thinks: "My job is to define and build the API."

Writes to block: Updates api_contract to {'path': '/get-weather', 'response': '...'}.

Starts working... (finds API, writes code...)

Writes to block: Updates backend_code with the FastAPI code.

FrontendAgent (wakes up at the same time):

Reads block: Sees api_contract is null.

Waits... (re-reads the block every few seconds).

Reads block: Aha! api_contract is no longer null.

Thinks: "Great, I have the contract. I can start building the UI against this mock contract while the backend is still being built."

Starts working... (writes HTML/JS based on the contract...)

Writes to block: Updates frontend_code with the HTML.

In this model, the agents work in parallel. The FrontendAgent doesn't need to wait for the BackendAgent to be finished, it only needs to wait for the contract to be defined. This is event-driven and far more efficient. The "shared memory" (the JSON block) becomes the "single source of truth" for the entire team, coordinating their work without direct messages.

Real-World Deployment: Letta Agent Services

This is how real-world agent systems are deployed. You don't run 10 agents in a single Python script.

Each agent (BackendAgent, FrontendAgent) is deployed as its own microservice in the cloud (a Letta agent service).

Each agent has its own API endpoint.

The "shared memory" is a managed cloud database (like Redis, Firestore, or a Letta-hosted memory store).

The ProjectManagerAgent "assigns tasks" by making API calls to the other agent services or, more likely, by updating a record in the shared database that the other agents are "listening" to.

This is the "LLMs as Operating Systems" title of the course made real. You have a "kernel" (the shared memory) and a set of "processes" (the specialized agents) that communicate and collaborate to execute complex, distributed tasks.

</details>

## Acknowledgement

This repository is for my own personal learning and educational purposes only. All course materials, concepts, and content are the property of DeepLearning.AI and Letta. I do not claim any ownership over the course's intellectual property. All licenses and copyrights are held by their respective owners.

I am grateful to the instructors and aformentioned organizations for providing such insightful and valuable material.