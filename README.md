# AgentsVille Trip Planner: AI Itinerary & Revision Agents

## Overview

An AI travel-planning system that builds a day-by-day itinerary for a trip to the fictional city of **AgentsVille**, checks it, and then improves it on its own.

It brings together four LLM reasoning techniques:

1. **Role-based prompting.** Each agent has a specific expert role, such as itinerary planner or weather judge.
2. **Chain-of-thought reasoning.** The planner writes a step-by-step `ANALYSIS` before its final JSON plan.
3. **ReAct prompting.** The revision agent works in **THOUGHT → ACTION → OBSERVATION** cycles and calls real tools.
4. **Feedback loops.** Evaluation functions find mistakes. The agent re-runs them as a tool until the plan passes.

Weather and activity data come from **mocked APIs**, so runs are repeatable and need no external services apart from the OpenAI API.

![Architecture](docs/architecture.png)

> The diagram source is [`docs/architecture.svg`](docs/architecture.svg).

## Objective

Given the travellers, their interests, the trip dates and a budget, the system produces a `TravelPlan` that:

* covers every day from arrival to departure,
* uses only activities that really exist on those dates, with no hallucinated events,
* matches each traveller's interests,
* avoids activities that bad weather would ruin,
* states a total cost that is correct and within budget, and
* includes the travellers' feedback (`TRAVELER_FEEDBACK`).

## Project Structure

```
TravelProgramAgent/
├── README.md                     ← this file
├── requirements.txt              ← pinned Python dependencies
├── .env.example                  ← copy to .env and add OPENAI_API_KEY
├── .gitignore
├── src/                          ← all code
│   ├── project_starter.py        ← main script (the full workflow)
│   ├── project_starter.ipynb     ← original notebook (same workflow, cell by cell)
│   └── project_lib.py            ← shared helpers used by both
├── docs/
│   ├── architecture.svg / .png   ← architecture diagram
│   ├── architecture_sketch.png   ← earlier hand-made architecture sketch
│   └── notes/
│       ├── architecture_notes.txt  ← high-level architecture notes
│       └── readme_template.txt     ← README outline from the course template
└── outputs/                      ← generated files (e.g. my_trip_narration.mp3)
```

| File | Responsibility |
|---|---|
| `src/project_starter.py` | Script version of the notebook. Markdown cells became comments, and notebook-only syntax is commented out. |
| `src/project_starter.ipynb` | Original notebook with the full workflow, cell by cell. It stays next to `project_lib.py` so its `from project_lib import ...` lines work. |
| `src/project_lib.py` | Helpers: `Interest` enum, `ChatAgent` base class, `do_chat_completion`, the mocked weather and activity APIs, `print_in_box`, and `narrate_my_trip`. |

## Data Models

All models are **Pydantic** `BaseModel`s, so LLM output is validated before it is used.

| Model | Stores |
|---|---|
| `Traveler` | `name`, `age`, `interests: List[Interest]` (Interest is an enum, e.g. tennis, cooking, art). |
| `VacationInfo` | `travelers`, `destination`, `date_of_arrival`, `date_of_departure`, `budget`. This is the input to the system. |
| `Weather` | `temperature`, `temperature_unit`, `condition`. |
| `Activity` | `activity_id`, `name`, `start_time`, `end_time`, `location`, `description`, `price`, `related_interests`. |
| `ActivityRecommendation` | One `activity` plus `reasons_for_recommendation`. |
| `ItineraryDay` | `date`, `weather`, and the list of `activity_recommendations` for that day. |
| `TravelPlan` | `city`, `start_date`, `end_date`, `total_cost`, `itinerary_days`. This is the output of both agents. |
| `EvaluationResults` | `success`, `failures`, `eval_functions`. Returned by `get_eval_results`. |

## How the code works, step by step

### 1. Setup
Creates an `OpenAI` client pointed at the Vocareum proxy (`https://openai.vocareum.com/v1`). The key comes from `OPENAI_API_KEY`, set in `.env` or in the environment. The default model is `gpt-4.1-mini` (`OpenAIModel` enum). `gpt-4.1` is used only for the feedback judge.

### 2. Vacation details
`VACATION_INFO_DICT` describes two travellers (Yuri and Hiro), the dates 2025-06-10 to 2025-06-12, and a budget of 130. `VacationInfo.model_validate` checks it, and a set of `assert`s confirms the structure.

### 3. Data gathering
For each date in `pd.date_range(arrival, departure)` the script calls `call_weather_api_mocked` and `call_activities_api_mocked`. The results are collected into `weather_for_dates_df` and `activities_for_dates_df`.

### 4. ItineraryAgent (chain of thought)
`ItineraryAgent` is a `ChatAgent` subclass. Its system prompt has four parts:

* **Role:** expert itinerary-planning agent.
* **Task:** respect preferences, weather and budget, with at least one activity a day.
* **Output format:** an `ANALYSIS:` section (traveller summary, weather review, activity matching, constraint check, daily plan, cost calculation), then `FINAL OUTPUT:` as JSON in the `TravelPlan` schema.
* **Context:** both DataFrames are inserted directly, so the model plans from real data.

`get_itinerary()` sends `vacation_info` as JSON, extracts the fenced ```` ```json ```` block, and validates it into **`travel_plan_1`**.

### 5. Evaluation functions
`get_eval_results()` runs a list of evals. Each eval raises `AgentError` when it fails, and the failures are collected into `EvaluationResults`.

| Eval | Checks | Uses an LLM? |
|---|---|---|
| `eval_start_end_dates_match` | The plan's dates equal the arrival and departure dates. | no |
| `eval_total_cost_is_accurate` | `total_cost` equals the sum of activity prices. | no |
| `eval_total_cost_is_within_budget` | `total_cost` ≤ `budget`. | no |
| `eval_itinerary_events_match_actual_events` | Every `activity_id` exists in the activity API, so nothing is hallucinated. | no |
| `eval_itinerary_satisfies_interests` | Each traveller gets at least one activity that matches their interests. | no |
| `eval_activities_and_weather_are_compatible` | An LLM judge returns `IS_COMPATIBLE` / `IS_INCOMPATIBLE` for each activity against that day's weather. | gpt-4.1-mini |
| `eval_traveler_feedback_is_incorporated` | An LLM judge checks `TRAVELER_FEEDBACK` and expects `FULLY_INCORPORATED`. | gpt-4.1 |

### 6. Tools
Tool descriptions for the prompt are generated from each function's docstring by `get_tool_descriptions_string()`.

* `calculator_tool(input_expression)` evaluates maths with `numexpr`, because LLMs make arithmetic mistakes.
* `get_activities_by_date_tool(date, city)` returns the real activities for a day, validated as `Activity`.
* `run_evals_tool(travel_plan)` runs every eval in `ALL_EVAL_FUNCTIONS` and returns `{success, failures}`.
* `final_answer_tool(final_output)` signals that the plan is finished.

### 7. ItineraryRevisionAgent (ReAct)
`run_react_cycle(travel_plan_1, max_steps=15)` sends the current plan to the agent, then loops:

1. The LLM replies with a **THOUGHT** and exactly one **ACTION** as JSON: `{"tool_name": ..., "arguments": {...}}`.
2. Python takes the text after `ACTION:`, fixes it with `repair_json`, and parses it with `json.loads`.
3. If the tool is `final_answer_tool`, the arguments are validated into **`travel_plan_2`** and the loop ends.
4. Otherwise `get_observation_string()` finds the tool, calls it with the arguments, and appends `OBSERVATION: ...` as a user message.
5. If 15 steps pass without a final answer, it raises `RuntimeError`.

The system prompt requires `run_evals_tool` to pass on the final plan **before** `final_answer_tool` is called. This is what closes the feedback loop.

### 8. Final check & output
The script asserts that `travel_plan_2` passes every eval. It then prints a table for each day (date, weather, activities). Finally `narrate_my_trip()` writes a fun narrated summary and saves a text-to-speech `.mp3` in `outputs/`.

## Agent Design: ReAct output format

```
THOUGHT:
<short reasoning about what to check, revise or evaluate next>

ACTION:
{"tool_name": "get_activities_by_date_tool", "arguments": {"date": "2025-06-10", "city": "AgentsVille"}}
```

* Each response contains **exactly one** tool call in JSON.
* The model never writes `OBSERVATION`. The Python code adds it.

## Setup and Usage

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` in the project root and put your key in it:

```
OPENAI_API_KEY=voc-your-key-here
```

Then either:

* **Script:** `python src/project_starter.py`. It works from any folder, because paths are resolved from the script's location. It makes many LLM calls, so each run uses API credits. The narration `.mp3` is saved in `outputs/`.
* **Notebook:** open `src/project_starter.ipynb` and run the cells in order. Start Jupyter so that the kernel's working folder is `src/`.

`ipython` is needed only for `narrate_my_trip`, which uses IPython's `display`.

## Challenges and Notes

* **Escaping braces in f-strings.** The ReAct prompt is an f-string, so its JSON examples use `{{ }}`.
* **Exact tool argument names.** `input_expression`, `date`, `city`, `travel_plan` and `final_output` must match the Python parameters exactly, or the tool call fails.
* **Datetime formats.** Activity times and plan dates must be in formats that Pydantic can parse.
* **Schema-shaped output.** Both agents must return JSON that validates as `TravelPlan`. `repair_json` handles small formatting slips.
* **Stochastic results.** The LLM gives different answers each run, so the ReAct loop may need several eval and fix rounds.

## Limitations

* Weather and activities are **mocked**. Data exists only for AgentsVille from 2025-06-10 to 2025-06-15.
* The field-by-field comparison in `eval_itinerary_events_match_actual_events` is commented out. That eval only checks that each activity ID exists, not that the copied details are accurate.
* The prompt text still has leftover template markers (`< --`) and typos. They don't break anything, but cleaning them up could improve the output.
* `TRAVELER_FEEDBACK` asks for at least **one** activity a day, while the project brief mentions **two**.
* `narrate_my_trip` is built for Jupyter. In a script the Markdown narration shows only as a placeholder, and you need to open the `.mp3` to hear it.

## Future Improvements

* Give the model clearer, structured feedback on why each eval failed.
* Rank activities by how well they match interests, weather and price, instead of leaving it entirely to the LLM.
* Use the API's native tool or function calling instead of parsing `ACTION:` text.
* Personalise the plan more, with per-traveller schedules and time-of-day preferences.
* Swap the mocked APIs for real weather and events sources.
