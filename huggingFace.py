# Instll transformer library
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests


#Initialize the processor and model

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Load and preprocess the image
#image = Image.open("/mnt/c/Users/chota/Downloads/Copilot_20260609_043409.png")
image_url = "'https://cdn.britannica.com/94/94494-050-DBA42467/Monarch-Butterfly.jpg"
image = Image.open(requests.get(image_url, stream=True).raw).convert('RGB')

# Define the question
question = "What is in the image?"

#prepare the image
inputs = processor(image, question, return_tensors="pt")

#Generate the caption
output = model.generate(**inputs)
# caption = processor.decode(output[0], skip_special_tokens=True)
answer = processor.decode(output[0], skip_special_tokens=True)

print("Generated Answer:", answer)



