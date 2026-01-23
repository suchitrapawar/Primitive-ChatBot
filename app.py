import gradio as gr
import string
from transformers import pipeline

_llm = None

def get_model():
    global _llm
    if _llm is None:
        _llm = pipeline("text2text-generation", model="google/flan-t5-small", max_length=256)
    return _llm

def norm(t):
    return t.lower().strip().translate(str.maketrans("", "", string.punctuation))

RAW_QA = {
    "Who is known as the father of the computer": "Charles Babbage",
    "What is the capital of Canada": "Ottawa",
    "Which planet is called the red planet": "Mars",
    "Who wrote Romeo and Juliet": "William Shakespeare",
    "What is the largest ocean in the world": "Pacific Ocean",
    "Who was the first president of the United States": "George Washington",
    "What is the currency of Japan": "Yen",
    "Which country is known as the land of the rising sun": "Japan",
    "What is the national animal of India": "Bengal Tiger",
    "Who discovered electricity": "Benjamin Franklin",
    "What is the capital of India": "New Delhi",
    "Who invented the telephone": "Alexander Graham Bell",
    "How many continents are there": "7",
    "What is the tallest mountain in the world": "Mount Everest",
    "Which is the smallest prime number": "2",
    "Which gas do humans breathe in to survive": "Oxygen",
    "What is the longest river in the world": "The Nile River",
    "What is a computer": "A computer is an electronic device that processes data according to instructions.",
    "What is hardware": "Hardware refers to the physical components of a computer.",
    "What is software": "Software is a set of instructions that tells a computer what to do.",
    "What is an operating system": "An operating system manages computer hardware and software resources.",
    "Difference between RAM and ROM": "RAM is volatile memory, while ROM is non-volatile memory.",
    "What is a network": "A network is a collection of computers connected to share resources and data.",
    "What is a database": "A database is an organized collection of data that allows easy access and management.",
    "What is Python": "Python is a high-level, interpreted programming language.",
    "What is Java": "Java is an object-oriented, platform-independent programming language.",
    "What is a function": "A function is a reusable block of code that performs a specific task.",
    "What is recursion": "Recursion is when a function calls itself.",
    "What is debugging": "Debugging is the process of finding and fixing errors in code.",
    "What is polymorphism in OOP": "Polymorphism allows the same method to behave differently.",
    "What is inheritance": "Inheritance allows one class to acquire properties of another.",
    "Difference between list and tuple in Python": "Lists are mutable, while tuples are immutable.",
    "What is a loop": "A loop is used to repeat a block of code multiple times.",
    "What is an array": "An array is a collection of elements of the same type stored in contiguous memory.",
    "What is the internet": "The internet is a global network connecting computers worldwide.",
    "What is an IP address": "An IP address uniquely identifies a device on a network.",
    "What is DNS": "DNS converts domain names into IP addresses.",
    "What is HTML": "HTML is used to create web pages.",
    "What is CSS": "CSS styles web pages.",
    "What is JavaScript": "JavaScript adds interactivity to web pages.",
    "Difference between HTTP and HTTPS": "HTTPS is secure and encrypted, while HTTP is not secure.",
    "What is a web server": "A web server stores and delivers web pages to clients.",
    "What is artificial intelligence": "Artificial intelligence simulates human intelligence in machines.",
    "What is machine learning": "Machine learning allows systems to learn from data.",
    "What is deep learning": "Deep learning uses neural networks with many layers.",
    "What is a neural network": "A neural network is inspired by the human brain.",
    "What is data science": "Data science extracts insights from data.",
    "What is natural language processing": "NLP is a branch of AI that deals with understanding human language.",
    "What is computer vision": "Computer vision enables machines to interpret visual information from the world."
}

QA = {norm(k): v for k, v in RAW_QA.items()}

def answer(q):
    if not q.strip():
        return "Please enter a question."
    n = norm(q)
    if n in QA:
        return QA[n]
    m = get_model()
    return m(f"Answer clearly and factually:\n{q}")[0]["generated_text"]

app = gr.Interface(
    fn=answer,
    inputs=gr.Textbox(label="Ask a question"),
    outputs=gr.Textbox(label="Answer"),
    title="GK & Technical QA App",
    description="Database + AI fallback"
)

if __name__ == "__main__":
    app.launch()
