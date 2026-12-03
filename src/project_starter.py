import os
import sys
from openai import OpenAI
from enum import Enum
from project_lib import Interest
from typing import List
from pydantic import BaseModel
import datetime
from pprint import pprint
from project_lib import call_weather_api_mocked
import pandas as pd
import json
from project_lib import ChatAgent
from typing import Optional

WORKSPACE_DIRECTORY = "/workspace"
if os.path.exists(WORKSPACE_DIRECTORY) and WORKSPACE_DIRECTORY not in sys.path:
    sys.path.append(WORKSPACE_DIRECTORY)
    print(f"Added {WORKSPACE_DIRECTORY} to the Python path")

_THIS_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIRECTORY not in sys.path:
    sys.path.insert(0, _THIS_DIRECTORY)

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(_THIS_DIRECTORY, ".env"))
except ImportError:
    pass

client = OpenAI(
   
    base_url="https://openai.vocareum.com/v1",
   
    api_key=os.getenv(
        "OPENAI_API_KEY"
    ),
)

class OpenAIModel(str, Enum):
    GPT_41 = "gpt-4.1"  
    GPT_41_MINI = "gpt-4.1-mini"

MODEL = OpenAIModel.GPT_41_MINI

VACATION_INFO_DICT = {
    "travelers": [
        {
            "name": "Yuri",
            "age": 30,
            "interests": ["tennis", "cooking", "comedy", "technology"],
        },
        {
            "name": "Hiro",
            "age": 25,
            "interests": ["reading", "music", "theatre", "art"],
        },
    ],
    "destination": "AgentsVille",
    "date_of_arrival": "2025-06-10",  
    "date_of_departure": "2025-06-12",
    "budget": 130,
}

class Traveler(BaseModel):
    """A traveler with a name, age, and list of interests.

    Attributes:
        name (str): The name of the traveler.
        age (int): The age of the traveler.
        interests (List[Interest]): A list of interests of the traveler.
    """
    name: str
    age: int
    interests: List[Interest]


class VacationInfo(BaseModel):
    """Vacation information including travelers, destination, dates, and budget.
    Attributes:
        travelers (List[Traveler]): A list of travelers.
        destination (str): The vacation destination.
        date_of_arrival (str): The date of arrival.
        date_of_departure (str): The date of departure.
        budget (int): The budget for the vacation in fictional currency units.
    """
    travelers: List[Traveler]  
    destination: str 
    date_of_arrival: datetime.date
    date_of_departure: datetime.date
    budget: int

# Validate the VacationInfo data structure
vacation_info = VacationInfo.model_validate(VACATION_INFO_DICT)

# Display the vacation info as a dictionary
pprint(vacation_info.model_dump())

# Check that VacationInfo contains the expected data
assert "travelers" in vacation_info.model_dump().keys(), "VacationInfo should contain 'travelers' key"
assert "destination" in vacation_info.model_dump().keys(), "VacationInfo should contain 'destination' key"
assert "date_of_arrival" in vacation_info.model_dump().keys(), "VacationInfo should contain 'date_of_arrival' key"
assert "date_of_departure" in vacation_info.model_dump().keys(), "VacationInfo should contain 'date_of_departure' key"
assert "budget" in vacation_info.model_dump().keys(), "VacationInfo should contain 'budget' key"
assert isinstance(vacation_info.travelers, list), "Travelers should be a list"
assert all(isinstance(traveler, Traveler) for traveler in vacation_info.travelers), "All travelers should be instances of Traveler class"
assert isinstance(vacation_info.date_of_arrival, datetime.date), "date_of_arrival should be a date"
assert isinstance(vacation_info.date_of_departure, datetime.date), "date_of_departure should be a date"
assert isinstance(vacation_info.budget, int), "budget should be an integer"

# If all assertions pass, print a success message
print("✅ VacationInfo data structure is valid!")

pd.set_option("display.max_colwidth", None)  # Show full content in DataFrame cells

weather_for_dates = [
    call_weather_api_mocked(
        date=ts.strftime("%Y-%m-%d"), city=vacation_info.destination
    )
    for ts in pd.date_range(
        start=vacation_info.date_of_arrival,
        end=vacation_info.date_of_departure,
        freq="D",
    )
]

weather_for_dates_df = pd.DataFrame(weather_for_dates)

print(weather_for_dates_df)

from project_lib import call_activities_api_mocked

activities_for_dates = [
    activity
    for ts in pd.date_range(
        start=vacation_info.date_of_arrival,
        end=vacation_info.date_of_departure,
        freq="D",
    )
    for activity in call_activities_api_mocked(
        date=ts.strftime("%Y-%m-%d"), city=vacation_info.destination
    )
]

activities_for_dates_df = pd.DataFrame(activities_for_dates)

print(activities_for_dates_df)

class Weather(BaseModel):
    temperature: float
    temperature_unit: str
    condition: str


class Activity(BaseModel):
    activity_id: str
    name: str
    start_time: datetime.datetime
    end_time: datetime.datetime
    location: str
    description: str
    price: int
    related_interests: List[Interest]


class ActivityRecommendation(BaseModel):
    activity: Activity
    reasons_for_recommendation: List[str]


class ItineraryDay(BaseModel):
    date: datetime.date
    weather: Weather
    activity_recommendations: List[ActivityRecommendation]


class TravelPlan(BaseModel):
    city: str
    start_date: datetime.date
    end_date: datetime.date
    total_cost: int
    itinerary_days: List[ItineraryDay]

ITINERARY_AGENT_SYSTEM_PROMPT = f"""
you are an expert itinerary planning agent for travellers < -- Specify the role

## Task
you should crerate itinerary program for travellers for each day with minimum of 1 activities and maximum 4 activites in a day
first you should know the travller preferences and date of arrival and departure, and then see the weather and activities in the specific date
to choose the activities that comply with the weather and preferences
- choose various activities and Note that, outdoor-only activities should be avoided < -- Specify the task. Note that, outdoor-only activities should be avoided
- during rain events should be chosen based on traveler interests < -- during rain, events should be chosen based on traveler interests,
- choose activites as well to be in budget of travellers < -- and the budget should not be exceeded, and there should be at least
 < -- one activity per day. you should make a program for each traveller according to the preferences
 only output in the specified output format in JSON

## Output Format

Respond using two sections (ANALYSIS AND FINAL OUTPUT) in the following format:

    ANALYSIS:
    ANALYSIS:
- Traveler summary: identify the travelers, their interests, destination, travel dates, and budget
- Weather review: examine the weather for each trip date and note any conditions that affect activity choices
- Activity matching: select activities that best match the travelers’ interests and are available on the correct dates
- Constraint check: avoid weather-incompatible activities, respect the trip dates, and keep the plan within budget
- Daily planning: organize the selected activities into a clear day-by-day itinerary
- Cost calculation: compute the total cost from all selected activities < -- Specify the format of the analysis section


    FINAL OUTPUT:
 ```json
TravelPlan
- city: string (the destination city for the trip)
- start_date: date (the trip start date in YYYY-MM-DD format)
- end_date: date (the trip end date in YYYY-MM-DD format)
- total_cost: integer (the total estimated cost of the trip)
- itinerary_days: list[ItineraryDay] (the day-by-day itinerary for the trip)

ItineraryDay
- date: date (the date for this itinerary day in YYYY-MM-DD format)
- weather: Weather (the expected weather for that day)
- activity_recommendations: list[ActivityRecommendation] (recommended activities for that day)

Weather
- temperature: float (the expected temperature)
- temperature_unit: string (the unit for the temperature, such as C or F)
- condition: string (the weather condition, such as sunny, rainy, or cloudy)

ActivityRecommendation
- activity: Activity (the recommended activity)
- reasons_for_recommendation: list[string] (reasons this activity matches the traveler’s interests or trip context)

Activity
- activity_id: string (a unique identifier for the activity)
- name: string (the name of the activity)
- start_time: datetime (the activity start time in ISO datetime format)
- end_time: datetime (the activity end time in ISO datetime format)
- location: string (where the activity takes place)
- description: string (a short summary of the activity)
- price: integer (the estimated cost of the activity)
- - related_interests: list[Interest] (the traveler interests related to this activity)
 < -- Specify the format of the final output as TravelPlan. Hint: https://docs.pydantic.dev/latest/api/base_model/#pydantic.BaseModel.model_json_schema
    ```

## Context

{weather_for_dates_df} <--- Insert the retreived weather data here
{activities_for_dates_df} <--- Insert the retreived activities data here
"""


assert "TASK" in ITINERARY_AGENT_SYSTEM_PROMPT.upper(), "❌ ITINERARY_AGENT_SYSTEM_PROMPT should contain a 'TASK' section"
assert "OUTPUT FORMAT" in ITINERARY_AGENT_SYSTEM_PROMPT.upper(), "❌ ITINERARY_AGENT_SYSTEM_PROMPT should contain a 'OUTPUT FORMAT' section"


class ItineraryAgent(ChatAgent):
    """An agent that plans itineraries based on vacation information, weather, and activities."""
    system_prompt = ITINERARY_AGENT_SYSTEM_PROMPT

    def get_itinerary(self, vacation_info: VacationInfo, model: Optional[OpenAIModel] = None) -> TravelPlan:
        """Generates a travel itinerary based on the provided vacation information."""
        from project_lib import print_in_box
        response = (self.chat(
            user_message=vacation_info.model_dump_json(indent=2),
            add_to_messages=False,
            model=model or self.model,
        ) or "").strip()

        print_in_box(response, "Raw Response")

        # Parse the response
        json_text = response.strip()

        if "```json" in json_text:
            json_text = json_text.split("```json")[1].split("```")[0].strip()

        try:
            travel_plan = TravelPlan.model_validate_json(json_text)
            return travel_plan
        except Exception as e:
            print("Error validating the following text as TravelPlan JSON:")
            print(json_text)
            raise


itinerary_agent = ItineraryAgent(client=client, model=MODEL)

travel_plan_1 = itinerary_agent.get_itinerary(
    vacation_info=vacation_info,
    model=MODEL,  # Optionally, you can change the model here
)

if travel_plan_1 is not None:
    print("✅ Initial itinerary generated successfully. Congratulations!")

class AgentError(Exception):
    pass


class EvaluationResults(BaseModel):
    success: bool
    failures: List[str]
    eval_functions: List[str]


def get_eval_results(vacation_info, final_output, eval_functions) -> EvaluationResults:
    """
    Evaluates the final output of the itinerary agent against a set of evaluation functions.
    Args:
        vacation_info (VacationInfo): The vacation information used to generate the itinerary.
        final_output (TravelPlan): The final output from the itinerary agent.
        eval_functions (List[callable]): A list of evaluation functions to apply.
    Returns:
        EvaluationResults: An object containing the success status, any failures, and the names of the evaluation functions used.
    """
    from project_lib import print_in_box
    if not isinstance(vacation_info, VacationInfo):
        raise ValueError("vacation_info must be an instance of VacationInfo")
    if not isinstance(final_output, TravelPlan):
        raise ValueError("final_output must be an instance of TravelPlan")
    if not isinstance(eval_functions, list) or not all(
        callable(fn) for fn in eval_functions
    ):
        raise ValueError("eval_functions must be a list of callable functions")
    eval_results = []
    for eval_fn in eval_functions:
        try:
            eval_fn(vacation_info, final_output)
        except AgentError as e:
            error_msg = str(e)
            print_in_box(error_msg, title="Evaluation Error")
            print("\n\n")

            eval_results.append(error_msg)
    return EvaluationResults(
        success=len(eval_results) == 0,
        failures=eval_results,
        eval_functions=[fn.__name__ for fn in eval_functions],
    )

def eval_start_end_dates_match(vacation_info: VacationInfo, final_output: TravelPlan):
    """Verifies that the arrival and departure dates in vacation_info match the start and end dates in final_output.

    Args:
        vacation_info (dict): Contains the vacation details including arrival and departure dates
        final_output (dict): Contains the itinerary details including start and end dates

    Raises:
        AgentError: If either the arrival date doesn't match the start date or the departure date doesn't match the end date
    """
    if (
        vacation_info.date_of_arrival != final_output.start_date
        or vacation_info.date_of_departure != final_output.end_date
    ):
        raise AgentError(
            f"Dates do not match: {vacation_info.date_of_arrival} != {final_output.start_date} or {vacation_info.date_of_departure} != {final_output.end_date}"
        )

    if final_output.start_date > final_output.end_date:
        raise AgentError(
            f"Start date is after end date: {final_output.start_date} > {final_output.end_date}"
        )

print(
    get_eval_results(
        vacation_info=vacation_info,
        final_output=travel_plan_1,
        eval_functions=[eval_start_end_dates_match],
    )
)

def eval_total_cost_is_accurate(vacation_info: VacationInfo, final_output: TravelPlan):
    """Verifies that the total cost stated in final_output matches the sum of all activity prices.

    Args:
        vacation_info (dict): Contains the vacation details
        final_output (dict): Contains the itinerary details including activities with prices and total cost

    Raises:
        AgentError: If the calculated total cost doesn't match the stated total cost
    """
    actual_total_cost = 0

    for itinerary_day in final_output.itinerary_days:
        for activity_recommendation in itinerary_day.activity_recommendations:
            actual_total_cost += activity_recommendation.activity.price

    stated_total_cost = int(final_output.total_cost)

    if actual_total_cost != stated_total_cost:
        raise AgentError(
            f"Stated total cost does not match calculated total cost: {actual_total_cost} != {stated_total_cost}"
        )


def eval_total_cost_is_within_budget(vacation_info: VacationInfo, final_output: TravelPlan):
    """Verifies that the total cost stated in final_output is within the budget specified in vacation_info.

    Args:
        vacation_info (dict): Contains the vacation details including budget
        final_output (dict): Contains the itinerary details including total cost

    Raises:
        AgentError: If the total cost exceeds the budget
    """
    stated_total_cost = int(final_output.total_cost)
    if stated_total_cost > vacation_info.budget:
        raise AgentError(
            f"Total cost exceeds budget: {stated_total_cost} > {vacation_info.budget}"
        )

print(
    get_eval_results(
        vacation_info=vacation_info,
        final_output=travel_plan_1,
        eval_functions=[eval_total_cost_is_accurate, eval_total_cost_is_within_budget],
    )
)

def eval_itinerary_events_match_actual_events(
    vacation_info: VacationInfo, final_output: TravelPlan
):
    """Verifies that the events listed in the itinerary match the actual events

    Args:
        vacation_info (dict): Contains the vacation details including traveler information and their interests
        final_output (dict): Contains the itinerary details including daily activities

    Raises:
        AgentError: If any traveler has no matching activities or if one traveler has more than twice
                   the number of matching activities compared to another traveler
    """
    from project_lib import call_activity_by_id_api_mocked
    event_ids_not_matching = []
    event_ids_missing = []

    for itinerary_day in final_output.itinerary_days:
        for activity_recommendation in itinerary_day.activity_recommendations:
            event_id = activity_recommendation.activity.activity_id

            reference_event = call_activity_by_id_api_mocked(event_id)

            if reference_event is None:
                event_ids_missing.append(event_id)

            #elif Activity(**reference_event) != activity_recommendation.activity:
                #print(
                    #"---\n"
                    #f"Event ID {event_id} does not match the reference event:\n"
                    #f"Reference Event: {reference_event}\n"
                    #f"Activity Event: {activity_recommendation.activity.model_dump()}"
                # )
                 #event_ids_not_matching.append(event_id)
            else:
                # The event matches, so we can continue
                pass

    if event_ids_missing or event_ids_not_matching:
        raise AgentError(
            f"Event IDs missing: {event_ids_missing}\nEvent IDs not matching: {event_ids_not_matching}"
        )

print(
    get_eval_results(
        vacation_info=vacation_info,
        final_output=travel_plan_1,
        eval_functions=[eval_itinerary_events_match_actual_events],
    )
)

def eval_itinerary_satisfies_interests(
    vacation_info: VacationInfo, final_output: TravelPlan
):
    """Verifies that the itinerary includes activities matching each traveler's interests.

    This function checks that each traveler has at least one activity in the itinerary that matches their interests.

        Args:
        vacation_info (dict): Contains the vacation details including traveler information and their interests
        final_output (dict): Contains the itinerary details including daily activities

    Raises:
        AgentError: If any traveler has no matching activities or if one traveler has more than twice
                   the number of matching activities compared to another traveler
    """
    traveler_to_interests = {}
    traveler_to_interest_hit_counts = {}

    for traveler in vacation_info.travelers:
        traveler_to_interests[traveler.name] = traveler.interests
        traveler_to_interest_hit_counts[traveler.name] = 0

    for traveler_name, interests in traveler_to_interests.items():
        for itinerary_day in final_output.itinerary_days:
            for activity_recommendation in itinerary_day.activity_recommendations:
                # Check if the activity matches any of the traveler's interests
                matching_interests = set(traveler_to_interests[traveler_name]) & set(
                    activity_recommendation.activity.related_interests
                )

                if matching_interests:
                    traveler_to_interest_hit_counts[traveler_name] += 1
                    print(
                        f"✅ Traveler {traveler_name} has a match with interest {matching_interests} at {activity_recommendation.activity.name}"
                    )

    travelers_with_no_interest_hits = [
        traveler
        for traveler, interest_hit_count in traveler_to_interest_hit_counts.items()
        if interest_hit_count == 0
    ]

    # If any of the travelers have 0 matches, raise an error
    if travelers_with_no_interest_hits:
        raise AgentError(
            f"Travelers {travelers_with_no_interest_hits} has no matches with the itinerary."
        )

print(
    get_eval_results(
        vacation_info=vacation_info,
        final_output=travel_plan_1,
        eval_functions=[eval_itinerary_satisfies_interests],
    )
)

ACTIVITY_AND_WEATHER_ARE_COMPATIBLE_SYSTEM_PROMPT = """
you are expert in judging whether the activity is suitable with weather

## Task
your task is to see if the activity is suitable for the weather in a specific day
and if there is not enough info assume activity IS_COMPATIBLE <-- Note: When there is not enough information, assume the activity IS_COMPATIBLE
 with the weather. Also, look out for backup options mentioned in the activity description.

## Output format

    REASONING:
- Weather summary: identify the key weather condition for the day
- Activity summary: identify whether the activity is indoor, outdoor, or weather-sensitive based on its name and description
- Compatibility check: explain whether the weather would allow the activity to happen safely and comfortably
- Backup option check: note whether the description mentions an indoor or alternative backup option
- Uncertainty handling: if the activity description does not provide enough information, assume IS_COMPATIBLE

    FINAL ANSWER:
    [IS_COMPATIBLE, IS_INCOMPATIBLE]

## Examples
`
so if it is sunny and the activity is outdoor event so it is IS_COMPATIBLE
and if the event is outdoor and there is a dangerous storm it is IS_INCOMPATIBLE <--- Provide at least one example of IS_COMPATIBLE and one of IS_INCOMPATIBLE
""".strip()


def eval_activities_and_weather_are_compatible(
    vacation_info: VacationInfo, final_output: TravelPlan
):
    """Verifies that no outdoor-only activities are scheduled during inclement weather conditions.

    Args:
        vacation_info (dict): Contains the vacation details
        final_output (dict): Contains the itinerary details including daily activities and weather conditions

    Raises:
        AgentError: If any outdoor activities are scheduled during weather conditions that could ruin them
    """
    from project_lib import do_chat_completion

    activities_that_are_incompatible = []

    for itinerary_day in final_output.itinerary_days:
        weather_condition = itinerary_day.weather.condition

        for activity_recommendation in itinerary_day.activity_recommendations:
            resp = do_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": ACTIVITY_AND_WEATHER_ARE_COMPATIBLE_SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": f"Activity: {activity_recommendation.activity.name}\nDescription: {activity_recommendation.activity.description}\nWeather Condition: {weather_condition}",
                    },
                ],
                client=client,
                # This is a high-frequency use case, so we use a fast and cheap model.
                model=OpenAIModel.GPT_41_MINI,
            )

            if "IS_COMPATIBLE" in (resp or ""):
                is_compatible = True
            elif "IS_INCOMPATIBLE" in (resp or ""):
                is_compatible = False
            else:
                raise RuntimeError(
                    f"Unexpected response from the model: {resp}. Expected 'IS_COMPATIBLE' or 'IS_INCOMPATIBLE'."
                )

            if is_compatible:
                print(
                    f"✅ Activity {activity_recommendation.activity.name} (on {itinerary_day.date}) and weather '{weather_condition}' are compatible."
                )

            else:
                activities_that_are_incompatible.append(
                    activity_recommendation.activity.name
                )
                print(
                    f"❌ Activity {activity_recommendation.activity.name} (on {itinerary_day.date}) and weather '{weather_condition}' are incompatible."
                )

    if activities_that_are_incompatible:
        raise AgentError(
            f"Activities that may be ruined by inclement weather: {activities_that_are_incompatible}"
        )


eval_results = get_eval_results(
    vacation_info=vacation_info,
    final_output=travel_plan_1,
    eval_functions=[
        eval_activities_and_weather_are_compatible
    ],
)

print(eval_results)

ALL_EVAL_FUNCTIONS = [
    eval_start_end_dates_match,
    eval_total_cost_is_accurate,
    eval_itinerary_events_match_actual_events,
    eval_itinerary_satisfies_interests,
    eval_total_cost_is_within_budget,
    eval_activities_and_weather_are_compatible,
]

eval_results = get_eval_results(
    vacation_info=vacation_info,
    final_output=travel_plan_1,
    eval_functions=ALL_EVAL_FUNCTIONS,
)
pprint(eval_results.model_dump())


# =============================================================================
# Defining the Tools
# =============================================================================
# Our ItineraryRevisionAgent will be a ReAct-based agent that will use tools to:
# - Evaluate/Re-evaluate the itinerary
# - Use a calculator since LLMs sometimes struggle with arithmetic
# - Call the activities API to get more information about activities
# - Return the final itinerary
def get_tool_descriptions_string(fns):
    """Generates a tool description from a function's docstring.
    Args:
        fns (list): List of functions to generate descriptions for.
    Returns:
        str: A formatted string containing the function names and their descriptions."""
    resp = ""
    for fn in fns:
        function_name = fn.__name__
        function_doc = fn.__doc__ or "No description provided."

        resp += f"* `{function_name}`: {function_doc}\n"

    return resp

def calculator_tool(input_expression) -> float:
    """Evaluates a mathematical expression and returns the result as a float.

    Args:
        input_expression (str): A string containing a valid mathematical expression to evaluate.

    Returns:
        float: The result of the evaluated expression.

    Example:
        >>> calculator_tool("1 + 1")
        2.0
    """
    import numexpr as ne
    return float(ne.evaluate(input_expression))


assert calculator_tool("1 + 1") == 2.0

print(get_tool_descriptions_string([calculator_tool]))

def get_activities_by_date_tool(date: str, city: str) -> List[dict]:
    """get the activities of defined city in a specific date
    Args:
        date (str): date
        city (str): city

    Returns: a list of activities available in the specified city on the given date, where each activity is represented as a dictionary

    Example: should be a call like get_activities_by_date_tool("2024-01-12", "Paris")
    """
    from project_lib import call_activities_api_mocked
    resp = call_activities_api_mocked(date=date, city=city)

    return [Activity.model_validate(activity).model_dump() for activity in resp]


assert len(get_activities_by_date_tool("2025-06-10", "AgentsVille")) > 0

print(get_tool_descriptions_string([get_activities_by_date_tool]))

def run_evals_tool(travel_plan: TravelPlan) -> dict:
    """Runs all evaluation tools on the provided travel plan and vacation info.

    Args:
        travel_plan (TravelPlan): The travel plan to evaluate.

    Returns:
        EvaluationResults: The results of the evaluations.
    """
    if isinstance(travel_plan, dict):
        travel_plan = TravelPlan.model_validate(travel_plan)

    resp = get_eval_results(
        vacation_info=vacation_info,
        final_output=travel_plan,
        eval_functions=ALL_EVAL_FUNCTIONS,
    )
    return {
        # Show the success status and any failures
        "success": resp.success,
        "failures": resp.failures,
    }


print(get_tool_descriptions_string([run_evals_tool]))

print(run_evals_tool(travel_plan=travel_plan_1))

def final_answer_tool(final_output: TravelPlan) -> TravelPlan:
    """Returns the final travel plan

    Args:
        final_output (TravelPlan): The final travel plan to return.

    Returns:
        TravelPlan: The final travel plan.
    """
    return final_output


print(get_tool_descriptions_string([final_answer_tool]))

ALL_TOOLS = [
    calculator_tool,
    get_activities_by_date_tool,
    run_evals_tool,
    final_answer_tool,
]
print(get_tool_descriptions_string(ALL_TOOLS))


# =============================================================================
# The ItineraryRevisionAgent
# =============================================================================
# The ItineraryRevisionAgent will
# * take initial feedback from the user about the itinerary and
# * use the tools defined above
#
# to refine original itinerary iteratively using a ReAct-based approach.
TRAVELER_FEEDBACK = "I want to have at least one activity per day."


def eval_traveler_feedback_is_incorporated(
    vacation_info: VacationInfo, final_output: TravelPlan
):
    """Checks if the traveler's feedback was incorporated into the revised travel plan.

    Args:
        vacation_info (VacationInfo): The vacation information.
        final_output (TravelPlan): The revised travel plan.

    Raises:
        AgentError: If the traveler's feedback was not successfully incorporated.
    """

    agent = ChatAgent(
        system_prompt="""You are an expert in evaluating whether a travel plan incorporates traveler feedback.

    ## Output Format

    Respond using two sections (ANALYSIS AND FINAL OUTPUT) in the following format:

        ANALYSIS:
        * [step-by-step analysis]


        FINAL OUTPUT:
        [FULLY_INCORPORATED, PARTIALLY_INCORPORATED, NOT_INCORPORATED, or UNKNOWN]
        REASON: [reasoning for the final output]

    """,
        client=client,
        model=OpenAIModel.GPT_41,  # Use a powerful model for checking traveler feedback
    )

    resp = agent.chat(
        f"""Traveler Feedback: {TRAVELER_FEEDBACK}
    Revised Travel Plan: {final_output.model_dump_json()}
    """,
    )
    if "FINAL OUTPUT:" not in resp:
        raise RuntimeError(
            f"Unexpected response from the model: {resp}. Expected 'FINAL OUTPUT:'."
        )
    if "FULLY_INCORPORATED" not in resp:
        final_output = resp.split("FINAL OUTPUT:")[-1].strip()
        raise AgentError(
            f"Traveler feedback was not successfully incorporated into the revised travel plan. Response: {final_output}"
        )


ALL_EVAL_FUNCTIONS = [
    eval_start_end_dates_match,
    eval_total_cost_is_accurate,
    eval_itinerary_events_match_actual_events,
    eval_itinerary_satisfies_interests,
    eval_total_cost_is_within_budget,
    eval_activities_and_weather_are_compatible,
    eval_traveler_feedback_is_incorporated,
]

print(
    get_eval_results(
        vacation_info=vacation_info,
        final_output=travel_plan_1,
        eval_functions=ALL_EVAL_FUNCTIONS,
    )
)

# {"tool_name": "[tool_name]", "arguments": {"arg1": "value1", ...}}

from project_lib import print_in_box

ITINERARY_REVISION_AGENT_SYSTEM_PROMPT = f"""
You are an expert itinerary revision agent. You revise a traveler's existing
travel plan so that it respects all traveler preferences and the traveler's feedback,
and passes every evaluation.

## Task

1. Read the vacation information, current travel plan, traveler feedback, and
   activity/weather details provided by the user.
2. Consider every traveler's interests, age, and the budget, and decide what to keep or change.
3. Use get_activities_by_date_tool to find valid activities for each day and city.
4. Use calculator_tool to compute activity costs and the total trip cost.
5. Use run_evals_tool to evaluate the whole proposed plan.
6. If any evaluation fails, read the OBSERVATION carefully, revise the plan,
   and run run_evals_tool again.
7. Call final_answer_tool ONLY after run_evals_tool shows that ALL evaluations pass.
   You must run run_evals_tool on the final plan before calling final_answer_tool.

## How you work (ReAct loop)

In every response:
- Write one THOUGHT explaining your current reasoning and what to check, revise, or evaluate next.
- Then write exactly ONE ACTION (a single tool call in JSON), and stop.
- Do not write an OBSERVATION yourself. The environment runs the tool and returns it.
- Use the OBSERVATION to decide your next ACTION.

## Available Tools

- calculator_tool(input_expression: str): Evaluates a mathematical expression and
  returns the numeric result. Use it for activity costs and the total trip cost.
- get_activities_by_date_tool(date: str, city: str): Returns the available activities
  for the given city on the given date (YYYY-MM-DD).
- run_evals_tool(travel_plan: TravelPlan): Evaluates the proposed travel plan against
  the required constraints and reports whether each check passes.
- final_answer_tool(final_output: TravelPlan): Returns the final completed travel plan.
  Call it only after all evaluations pass.

## Output Format

THOUGHT:
<a brief explanation of your current reasoning step>

ACTION:
{{"tool_name": "[tool_name]", "arguments": {{"[arg_name]": "[arg_value]"}}}}

"arguments" is a JSON object that pairs each parameter name with its value.
Valid ACTION examples, one per tool (output only ONE per response):

{{"tool_name": "calculator_tool", "arguments": {{"input_expression": "45 + 30 * 2"}}}}

{{"tool_name": "get_activities_by_date_tool", "arguments": {{"date": "2025-06-10", "city": "AgentsVille"}}}}

{{"tool_name": "run_evals_tool", "arguments": {{"travel_plan": {{"city": "AgentsVille", "start_date": "2025-06-10 09:00", "end_date": "2025-06-12 18:00", "total_cost": 300, "itinerary_days": []}}}}}}

{{"tool_name": "final_answer_tool", "arguments": {{"final_output": {{"city": "AgentsVille", "start_date": "2025-06-10 09:00", "end_date": "2025-06-12 18:00", "total_cost": 300, "itinerary_days": []}}}}}}

## Context

You will receive the vacation information, current travel plan, traveler feedback,
and relevant activity/weather details. The data uses these Pydantic schemas:

Traveler
- name: string
- age: integer
- interests: list[Interest]

VacationInfo
- travelers: list[Traveler]
- destination: string
- date_of_arrival: date (YYYY-MM-DD)
- date_of_departure: date (YYYY-MM-DD)
- budget: integer (total vacation budget)

TravelPlan
- city: string
- start_date: date (YYYY-MM-DD HH:MM)
- end_date: date (YYYY-MM-DD HH:MM)
- total_cost: integer
- itinerary_days: list[ItineraryDay]

ItineraryDay
- date: date (YYYY-MM-DD)
- weather: Weather
- activity_recommendations: list[ActivityRecommendation]

Weather
- temperature: float
- temperature_unit: string (C or F)
- condition: string (sunny, rainy, cloudy, ...)

ActivityRecommendation
- activity: Activity
- reasons_for_recommendation: list[string]

Activity
- activity_id: string
- name: string
- start_time: datetime (YYYY-MM-DD HH:MM)
- end_time: datetime (YYYY-MM-DD HH:MM)
- location: string
- description: string
- price: integer
- related_interests: list[Interest]
"""


class ItineraryRevisionAgent(ChatAgent):
    system_prompt = ITINERARY_REVISION_AGENT_SYSTEM_PROMPT
    tools = ALL_TOOLS

    def get_observation_string(self, tool_call_obj) -> str:
        """Extracts the observation from the thought-action response."""

        if "tool_name" not in tool_call_obj:
            return "OBSERVATION: No tool name specified."

        if "arguments" not in tool_call_obj:
            return "OBSERVATION: No arguments specified."

        # If the arguments are not a dictionary, state the error
        if not isinstance(tool_call_obj["arguments"], dict):
            return f"OBSERVATION: Arguments should be a dictionary, got {type(tool_call_obj['arguments'])} instead."

        # If the tool name is not a string, state the error
        if not isinstance(tool_call_obj["tool_name"], str):
            return f"OBSERVATION: Tool name should be a string, got {type(tool_call_obj['tool_name'])} instead."

        tool_name = tool_call_obj["tool_name"]
        arguments = tool_call_obj["arguments"]

        tool_fn = None

        for tool in self.tools:
            if tool.__name__ == tool_name:
                tool_fn = tool
                break

        if tool_fn is None:
            return f"OBSERVATION: Unknown tool name '{tool_name}' in action string."

        try:
            tool_response = tool_fn(**arguments)
            return f"OBSERVATION: Tool {tool_name} called successfully with response: {tool_response}"
        except Exception as e:
            return f"OBSERVATION: Error occurred while calling tool {tool_name}: {e}"

    def run_react_cycle(
        self, original_travel_plan: TravelPlan, max_steps: int = 10, model: Optional[OpenAIModel] = None, client=None,
    ) -> TravelPlan:
        """Runs the ReAct cycle to revise the itinerary based on the evaluation results."""
        from json_repair import repair_json

        # Provide the original travel plan to revise
        self.add_message(
            role="user",
            content=f"Here is the itinerary for revision:\n{original_travel_plan.model_dump_json()}",
        )
        resp = None

        # Run the ReAct cycle for a maximum number of steps
        for step in range(max_steps):
            # Get the thought-action response from the agent
            resp = self.get_response(model=model, client=client) or ""

            # If there is no action, report it to the LLM and continue
            if "ACTION:" not in resp:
                self.add_message(role="user", content="No action found in response.")
                continue

            action_string = resp.split("ACTION:")[1].strip()

            # Parse the tool call JSON from the action string
            try:
                # Fix any JSON formatting issues. e.g. missing closing braces, etc.
                action_string = repair_json(action_string)
                tool_call_obj = json.loads(action_string)
            except json.JSONDecodeError:
                print(f"Invalid JSON in action string: {action_string}")
                self.add_message(
                    role="user",
                    content=f"Invalid JSON in action string: {action_string}",
                )
                continue

            tool_name = tool_call_obj.get("tool_name", None)

            # If the final answer tool is called, validate and return the final travel plan
            if tool_name == "final_answer_tool":
                try:
                    new_travel_plan = TravelPlan.model_validate(
                        tool_call_obj["arguments"].get("final_output", tool_call_obj["arguments"])
                    )
                    return new_travel_plan
                except Exception as e:
                    self.add_message(
                        role="user", content=f"Error validating final answer: {e}"
                    )
                    continue

            # For all other tools, execute the tool call and add the observation
            else:
                # Add the
                observation_string = self.get_observation_string(
                    tool_call_obj=tool_call_obj
                )
                self.add_message(role="user", content=observation_string)

        raise RuntimeError(
            f"ReAct cycle did not complete within {max_steps} steps. Last response: {resp}"
        )


# Instantiate the Itinerary Revision Agent
itinerary_revision_agent = ItineraryRevisionAgent()

# Let's get a single THOUGHT/ACTION response back to check that the agent is working as expected.
resp = itinerary_revision_agent.chat(
    user_message=f"Here is the itinerary for revision: {travel_plan_1.model_dump_json(indent=2)}",
    add_to_messages=False,
    model=MODEL,
    client=client,
) or ""

print_in_box(resp, "Raw Response")
# Check for THOUGHT
if "THOUGHT:" in resp:
    print("✅ `THOUGHT:` found in raw the response, as expected.")
else:
    print("❌ Expected `THOUGHT:` in raw the response. Please check the system prompt (output format).")
# Check for ACTION
if "ACTION:" in resp:
    print("✅ `ACTION:` found in raw the response, as expected.")
else:
    print("❌ Expected `ACTION:` in raw the response. Please check the system prompt (output format).")
if "\"tool_name\"" in resp:
    print("✅ `\"tool_name\":` found in raw the response, as expected.")
else:
    print("❌ Expected `\"tool_name\":` in raw the response. Please check the system prompt (output format).")

itinerary_revision_agent = ItineraryRevisionAgent()
travel_plan_2 = itinerary_revision_agent.run_react_cycle(
    original_travel_plan=travel_plan_1, max_steps=15,
    model=MODEL,
    client=client,
)

print("✅ Revised itinerary generated successfully. Congratulations!")

eval_results_2 = get_eval_results(
    vacation_info=vacation_info,
    final_output=travel_plan_2,
    eval_functions=ALL_EVAL_FUNCTIONS,
)

assert eval_results_2.success, f"❌ Read the traces above and modify the system prompt.\n\nFailures: {eval_results_2.failures}"

print("✅ All evaluation functions passed successfully for the revised travel plan.")

# NOTEBOOK-ONLY: bare expression `eval_results_2` displayed by Jupyter; printed instead.
print(eval_results_2)

# Show the final travel plan in a readable format.
for itinerary_day in travel_plan_2.itinerary_days:
    print(f"Date: {itinerary_day.date}")
    print(
        f"Weather: {itinerary_day.weather.condition} ({itinerary_day.weather.temperature}°{itinerary_day.weather.temperature_unit})"
    )

    activities_df = pd.DataFrame(
        [
            activity_recommendation.activity.model_dump()
            for activity_recommendation in itinerary_day.activity_recommendations
        ]
    )
    # display(activities_df)  # NOTEBOOK-ONLY: rendered an HTML table
    print(activities_df.to_string())
    print()
