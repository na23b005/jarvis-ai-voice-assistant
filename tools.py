from langchain_community.tools import DuckDuckGoSearchRun
import os
import requests
import openai
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv

def searchWeb(parameters):
    query = parameters.get("query")
    results = DuckDuckGoSearchRun(query=query)
    return results

def save_to_txt(parameters):
    filename= parameters.get("filename")
    data = parameters.get("data")

    formatted_data = f"{data}"

    with open(filename, "a", encoding="utf-8") as file:
        file.write(formatted_data + "\n")

def create_html_file(parameters):
    filename = parameters.get("filename")
    data = parameters.get("data")
    title = parameters.get("title")

    formatted_html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{title}</title>
    </head>
    <body>
        <h1>{title}</h1>
        <div>{data}</div>
    </body>
    </html>
    """
    with open(filename, "w", encoding="utf-8") as file:
        file.write(formatted_html)

def generate_image(parameters):
    prompt = parameters.get("prompt")
    size = parameters.get("size", "1024x1024")  # Default size
    save_dir = parameters.get("save_dir", "generated_images")  # Default save directory
    filename = parameters.get("filename")
    """Generate an image based on a text prompt using DALL-E and save it locally"""
    # Create the save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    filename = filename if filename.endswith(".png") else filename + ".png"
    file_path = os.path.join(save_dir, filename)

    load_dotenv()

    openai.api_key = os.getenv("OPENAI_API_KEY")

    client = openai.OpenAI()

    response = client.images.generate(
    model="dall-e-3",
    prompt=prompt,
    size=size,
    quality="standard",
    n=1,
)
    image_url = response.data[0].url
    print(response)
    
    # Download and save the image
    img_response = requests.get(image_url)
    image = Image.open(BytesIO(img_response.content))
    image.save(file_path)


available_tools = {
    "searchWeb": searchWeb,
    "saveToTxt": save_to_txt,
    "createHtmlFile": create_html_file,
    "generateImage": generate_image,
}

ollama_tools = [
    {
        "type": "function",
        "function": {
            "name": "searchWeb",
            "description": "Search the web for a given query and return matching search results snippet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The query to search the web for."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "saveToTxt",
            "description": "Create or append text data to a local text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The path or name of the text file to write to."
                    },
                    "data": {
                        "type": "string",
                        "description": "The text content to append to the file."
                    }
                },
                "required": ["filename", "data"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "createHtmlFile",
            "description": "Create a new local HTML file with a title and content body.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The path or name of the HTML file to create (e.g., 'index.html')."
                    },
                    "title": {
                        "type": "string",
                        "description": "The title of the HTML document."
                    },
                    "data": {
                        "type": "string",
                        "description": "The HTML content/body to insert inside the page."
                    }
                },
                "required": ["filename", "title", "data"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generateImage",
            "description": "Generate an image using DALL-E-3 based on a text prompt and save it locally.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "A detailed descriptive text prompt of the image to generate."
                    },
                    "filename": {
                        "type": "string",
                        "description": "The filename (e.g. 'dog') to save the image as."
                    },
                    "size": {
                        "type": "string",
                        "description": "The resolution of the generated image. Defaults to '1024x1024'.",
                        "enum": ["256x256", "512x512", "1024x1024"]
                    },
                    "save_dir": {
                        "type": "string",
                        "description": "The directory where the image should be saved. Defaults to 'generated_images'."
                    }
                },
                "required": ["prompt", "filename"]
            }
        }
    }
]