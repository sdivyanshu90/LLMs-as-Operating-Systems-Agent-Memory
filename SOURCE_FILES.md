**Notebook source files**

The source companions below preserve notebook cell order and explanations in readable code blocks. Python uses `# %%` cell markers; TypeScript uses `// %%`. The original notebooks retain their saved visualizations and course context. GitHub language statistics exclude `.ipynb` files through `.gitattributes` and count eligible implementation source normally.

Use the original notebook's environment, dependency versions, datasets, credentials and working directory. This conversion does not supply missing course helpers or fill exercise placeholders. It does not execute training, external APIs, shell commands or setup cells during validation. Review setup and execution cells before running a whole lesson.

Run ordinary Python companions with `python "path/to/lesson.py"`, or open their cells in an editor supporting Python percent scripts. Files marked **IPython** retain notebook magics and shell commands: install IPython in the lesson environment and run `ipython "path/to/lesson.py"`. Files marked **async** have an `async def main()` entry point; run the whole script to preserve its event loop. Script validation checks Python syntax, not availability or behavior of the original dependencies.

TypeScript companions preserve the Deno runtime identified by their notebooks. Run them in the original Deno environment with the permissions and dependencies required by that lesson. Repeated notebook declarations use mutable bindings and reassignment in the script. React component variants are separate `.tsx` modules in the adjacent `.components` directory; the lesson's frontend-injection helpers still require the original course environment. No Python translation is implied for TypeScript code.

| Notebook | Source companion | Execution notes |
|---|---|---|
| [notebooks/Notebook_1-Implementing_Editable_Memory.ipynb](notebooks/Notebook_1-Implementing_Editable_Memory.ipynb) | [notebooks/Notebook_1-Implementing_Editable_Memory.py](notebooks/Notebook_1-Implementing_Editable_Memory.py) | Python |
| [notebooks/Notebook_2-Building_agents_with_Letta.ipynb](notebooks/Notebook_2-Building_agents_with_Letta.ipynb) | [notebooks/Notebook_2-Building_agents_with_Letta.py](notebooks/Notebook_2-Building_agents_with_Letta.py) | Python |
| [notebooks/Notebook_3-Customizing_memory_management_in_MemGPT.ipynb](notebooks/Notebook_3-Customizing_memory_management_in_MemGPT.ipynb) | [notebooks/Notebook_3-Customizing_memory_management_in_MemGPT.py](notebooks/Notebook_3-Customizing_memory_management_in_MemGPT.py) | Python |
| [notebooks/Notebook_4-Agentic_RAG_and_Accessing_External_Memory.ipynb](notebooks/Notebook_4-Agentic_RAG_and_Accessing_External_Memory.ipynb) | [notebooks/Notebook_4-Agentic_RAG_and_Accessing_External_Memory.py](notebooks/Notebook_4-Agentic_RAG_and_Accessing_External_Memory.py) | Python |
| [notebooks/Notebook_5-Orchestrating_Agents_with_MemGPT.ipynb](notebooks/Notebook_5-Orchestrating_Agents_with_MemGPT.ipynb) | [notebooks/Notebook_5-Orchestrating_Agents_with_MemGPT.py](notebooks/Notebook_5-Orchestrating_Agents_with_MemGPT.py) | Python |
