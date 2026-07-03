import os
from ollama import Client
from dotenv import load_dotenv

load_dotenv()

# --- Initialize client ONCE ---
api_key = os.getenv('OLLAMA_API_KEY')

if not api_key:
    raise ValueError("OLLAMA_API_KEY not found in environment variables.")

client = Client(
    host='https://api.ollama.com',
    headers={'Authorization': f'Bearer {api_key}'}
)


# --- Reusable function ---
def call_gemma(system_prompt, user_prompt, image_path=None):
    try:
        message = {
            'role': 'user',
            'content': user_prompt
        }

        # If image is provided, attach it
        if image_path:
            with open(image_path, "rb") as img:
                message["images"] = [img.read()]

        response = client.chat(
            model='gemma4:31b',
            messages=[
                {'role': 'system', 'content': system_prompt},
                message
            ],
            stream=True
        )

        full_content = ""
        for chunk in response:
            if 'message' in chunk and 'content' in chunk['message']:
                full_content += chunk['message']['content']
        
        return full_content

    except Exception as e:
        return f"Error: {e}"


def call_gemma_multi_image(system_prompt, user_prompt, image_paths=None, temperature=None):
    try:
        message = {
            'role': 'user',
            'content': user_prompt
        }

        images_bytes = []
        if image_paths:
            for p in image_paths:
                with open(p, "rb") as img:
                    images_bytes.append(img.read())

        if images_bytes:
            message["images"] = images_bytes

        options = {}
        if temperature is not None:
            options['temperature'] = temperature

        chat_kwargs = {
            'model': 'gemma4:31b',
            'messages': [
                {'role': 'system', 'content': system_prompt},
                message
            ],
            'stream': True
        }
        
        if options:
            chat_kwargs['options'] = options

        response = client.chat(**chat_kwargs)

        full_content = ""
        for chunk in response:
            if 'message' in chunk and 'content' in chunk['message']:
                full_content += chunk['message']['content']
        
        return full_content

    except Exception as e:
        return f"Error: {e}"


# --- Example usage ---
if __name__ == "__main__":
    output = call_gemma(
        system_prompt="You are a helpful assistant.",
        user_prompt="Describe this image.",
        # image_path="test.jpg"  # or None if no image
    )

    print(output)