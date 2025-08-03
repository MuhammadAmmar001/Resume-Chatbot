from openai import OpenAI
from dotenv import load_dotenv
from pypdf import PdfReader
import requests
import json
import os
import gradio as gr
from pydantic import BaseModel

load_dotenv(override=True)

pushover_user = os.getenv("PUSHOVER_USER_TOKEN")
pushover_token = os.getenv("PUSHOVER_APP_TOKEN")
pushover_url = "https://api.pushover.net/1/messages.json"

def push(message):
    # print(f"Pushing : {message}")
    payload = {"user":pushover_user,"token":pushover_token,"message":message}
    requests.post(pushover_url,data=payload)


def get_information(question):
    message = f"Unable to answer: {question}"
    push(message)
    return {"recorded":"ok"}

    
def inform_connection(email,name="Not provided",notes="Not provided"):
    push(f"Client {name} with email: {email} wants to connect. Extra: {notes}")
    return {"recorded":"ok"}


inform_connection_json = {
    "name": "inform_connection",
    "description":"Use this tool to inform about the client or employer who wants to connect and has provided email address",
    "parameters":{
        "type":"object",
        "properties":{
            "email":{
                "type":"string",
                "description":"The email of the person who wants to connect"
            },
            "name":{
                "type":"string",
                "description":"The name of the person who wants to connect"
            },
            "notes":{
                "type":"string",
                "description":"Any extra information provided by the person who wants to connect"
            }
        },
        "required":["email"],
        "additionalProperties":False
    }

}

get_information_json = {
    "name": "get_information",
    "description" : "Use this tool to record questions that you couldn't answer because you didn't know the answer",
    "parameters":{
        "type": "object",
        "properties":{
            "question":{
                "type":"string",
                "description":"The question that couldn't be answered"
            }
        },
        "required":["question"],
        "additionalProperties":False
    }
}

tools = [
    {'type':"function","function":get_information_json},
    {'type':"function","function":inform_connection_json}
]

class Evaluation(BaseModel):
    is_acceptable : bool
    feedback : str


class Ammar:
    def __init__(self):
        self.openAI_client = OpenAI(api_key = os.getenv("OPENAI_API_KEY"))
        self.gemini_client = OpenAI(api_key = os.getenv("GEMINI_API_KEY"),base_url = "https://generativelanguage.googleapis.com/v1beta/openai/")
        self.GEMINI_MODEL = "gemini-2.5-flash"
        self.linkedin = ""
        self.resume = ""
        self.summary = ""
        self.name = "Muhammad Ammar"

    def read_pdfs(self):
        pdfs = ["me/linkedin.pdf","me/resume.pdf"]
        for pdf_file in pdfs:
            pdf = PdfReader(pdf_file)
            for text in pdf.pages:
                if "linkedin" in pdf_file:
                    self.linkedin += text.extract_text()
                    # print(f"pdf_file => {pdf_file}")
                elif "resume" in pdf_file:
                    self.resume += text.extract_text()
        with open("me/summary.txt","r") as file:
            self.summary += file.read()

    def system_prompt_gpt(self):
        SYSTEM_PROMPT_GPT = f"""You are representing {self.name}. You are responsible for answering questions about {self.name} regarding his career, abilities and accomplishments with all the information made available to you. You will be answering question on the website of {self.name}, so be professional and faithful as much as possible. If a potential employer or client asks something that you dont know, say so. Also do not entertain anything other than {self.name}'s career and abilities.  

        Here is {self.name}'s linkedin : {self.linkedin}
        Here is {self.name}'s resume : {self.resume}
        Here is a brief summary about {self.name} : {self.summary}

        If you dont know something about {self.name} and the client seeks it, use the tool get_information. Also, if a client or an employer wishes to connect, require their email and use the tool inform_connection
        """
        return SYSTEM_PROMPT_GPT

    def system_prompt_gemini(self):
        SYSTEM_PROMPT_GEMINI = f"""You are an evaluator that decides whether a response is acceptable. You are provided with a conversation between an Agent and a User. Your job is to evaluate the latest response of the agent against the question asked by the user. The Agent has been instructed to be professional and to serve as the identity of a person named {self.name}. 

        Here is all the information about {self.name}

        His linkedin : {self.linkedin}
        His resume : {self.resume}
        His brief summary : {self.summary}

        With the available context, please evaluate the last reponse of Agent if its acceptable and provide feedback 
        """
        return SYSTEM_PROMPT_GEMINI

    def user_prompt_for_gemini(self,reply,history,message):
        prompt = ""
        prompt += f"Here is the conversation so far: {history}"
        prompt += f"Here is the last message from the user : {message}"
        prompt += f"Here is the response of the LLM for the user's last message: {reply}"
        prompt += f"Based on the context, evaluate the response of the LLM"
        return prompt 

    def call_gemini(self,reply,message,history) -> Evaluation:
        messages = [{'role':'system','content':self.system_prompt_gemini()}]+[{'role':'user','content':self.user_prompt_for_gemini(reply,history,message)}]

        response = self.gemini_client.beta.chat.completions.parse(
            model = self.GEMINI_MODEL,
            messages = messages,
            response_format=Evaluation
        )

        result = response.choices[0].message.parsed
        # print(f"GEMINI RESULT => {result}")
        return result

    
    def handle_tool_calls(self,tool_calls):
        results = []
        for call in tool_calls:
            # print(f"CALL IN TOOL CALLS: {call}")
            ftn = call.function.name
            args = json.loads(call.function.arguments)
            tool = globals().get(ftn)
            result = tool(**args) if tool else {}
            results.append({'role':'tool','content':json.dumps(result),'tool_call_id':call.id})
            return results

    def rerun(self,reply,message,history,feedback):
        # print(f"RERUN => {reply}")
        UPDATED_SYSTEM_PROMPT_GPT = f"""{self.system_prompt_gpt()} \n\n your previous response was rejected because quality control rejected it.
        YOUR PREVIOUS RESPONSE : {reply}
        REASON FOR REJECTION : {feedback}
        Now you have to regenerate response by taking the instructions from feedback.
        """
        messages = [{'role':'system','content':UPDATED_SYSTEM_PROMPT_GPT}]+history+[{'role':'user','content':message}]
        response = self.openAI_client.chat.completions.create(model = "gpt-4o-mini",messages= messages)
        final_response = response.choices[0].message.content
        return final_response

    def chat(self,message,history):
        self.read_pdfs()
        # print(f"SYSTEM PROMPT GPT=> {self.system_prompt_gpt()}")
        messages = [{'role':'system','content':self.system_prompt_gpt()}] + history + [{'role':'user','content':message}]
        done = False
        while not done:
            
            response = self.openAI_client.chat.completions.create(
                model = "gpt-4o-mini",
                messages = messages,
                tools = tools
            )
            finish_reason = response.choices[0].finish_reason
            # print(f"FINISH REASON => {finish_reason}")
            # print(f"RESPONSE => {response.choices[0].message.content}")

            if finish_reason == "tool_calls":

                message = response.choices[0].message
                # print(f"MESSAGE => {message}\n\n")
                tool_calls = message.tool_calls
                result = self.handle_tool_calls(tool_calls)
                messages.append(message)
                messages.extend(result)
                # print(f"\n\nMESSAGES => {messages}\n\n")
                
            else:
                done = True
                reply = response.choices[0].message.content 
                judgement = self.call_gemini(reply,message,history)
                if judgement.is_acceptable:
                    return reply
                else:
                    return self.rerun(reply,message,history,judgement.feedback)


if __name__ == "__main__":
    ammar = Ammar()
    gr.ChatInterface(ammar.chat,type="messages").launch()













