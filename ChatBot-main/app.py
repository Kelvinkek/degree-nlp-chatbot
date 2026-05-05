from flask import Flask, render_template, request, jsonify


from transformers import AutoModelForCausalLM, AutoTokenizer, AlbertTokenizer
from transformers import BertForQuestionAnswering, BartForQuestionAnswering, RobertaForQuestionAnswering, AlbertForQuestionAnswering
from transformers import AutoModelForQuestionAnswering
import gensim.downloader as api
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import torch
import os
from PyPDF2 import PdfReader
import docx
import io
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
word_vectors = api.load("word2vec-google-news-300")

app = Flask(__name__)

@app.route("/")
def index():
    return render_template('chat.html')


@app.route("/upload", methods=["POST"])
def fileUpload():
    if 'file' not in request.files:
        return 'No file part'

    file = request.files['file']
    if file.filename == '':
        return 'No selected file'
    
    # Read the file into memory
    file_stream = io.BytesIO()
    file.save(file_stream)
    file_stream.seek(0)  # Reset file stream pointer to beginning


    # this will return a tuple of root and extension
    split_tup = os.path.splitext(file.filename)
    # extract the file name and extension
    file_name = split_tup[0]
    file_extension = split_tup[1]

    if file_extension == ".pdf":
        return readPDF(file_stream)
    elif file_extension == ".docx":
        return readDOCX(file_stream)
    elif file_extension == ".txt":
        return readTXT(file_stream)
    else:
        return "This QA system only accept .pdf, .docx, .txt"
   

def readPDF(file):
    # creating a pdf reader object
    reader = PdfReader(file)

    # printing number of pages in pdf file
    print(len(reader.pages))

    # extracting text from page
    text = ''
    for page in reader.pages:
        text += page.extract_text()

    write_tokenized_text(text)
    
    return "File uploaded successfully"

def readDOCX(file):
    doc = docx.Document(file)
    fullText = []
    for para in doc.paragraphs:
        fullText.append(para.text)

    text = '\n'.join(fullText)
    write_tokenized_text(text)

    return "File uploaded successfully"

def readTXT(file):
    file.seek(0)
    text = file.read().decode('utf-8')
    write_tokenized_text(text)
    
    return "File uploaded successfully"

def clean_text(text):
    # Remove special characters and digits
    cleaned_text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert to lowercase
    cleaned_text = cleaned_text.lower()
    # Remove extra whitespaces
    cleaned_text = ' '.join(cleaned_text.split())
    return cleaned_text

def remove_stopwords(tokens):
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [token for token in tokens if token not in stop_words]
    return filtered_tokens

def lemmatize_tokens(tokens):
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return lemmatized_tokens

def write_tokenized_text(text):
    # # Clean the text
    # cleaned_text = clean_text(text)
    
    # Tokenize the text
    tokens = word_tokenize(text)
    
    # # Remove stopwords
    # tokens = remove_stopwords(tokens)
    
    # # Lemmatize the tokens
    # lemmatized_tokens = lemmatize_tokens(tokens)

    with open('testing.txt', 'w', encoding='utf-8') as f:
        f.write(' '.join(tokens))


@app.route("/get", methods=["GET", "POST"])
def chat():
    question = request.form["msg"]

    selected_model = request.form["model"]

    # Choose the appropriate model based on the selected_model parameter
    if selected_model == "BERT":
        model_path = 'ChatBot-model/bert_model'
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForQuestionAnswering.from_pretrained(model_path)
    elif selected_model == "ROBERTA":
        model_path = 'ChatBot-model/roberta_model'
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = RobertaForQuestionAnswering.from_pretrained(model_path)
    elif selected_model == "ALBERT":
        model_path = 'ChatBot-model/albert_model'
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AlbertForQuestionAnswering.from_pretrained(model_path)
    elif selected_model == "BART":
        model_path = 'ChatBot-model/bart_model'
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = BartForQuestionAnswering.from_pretrained(model_path)
    elif selected_model == "T5":
        model_path = 'ChatBot-model/T5_model'
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForQuestionAnswering.from_pretrained(model_path, trust_remote_code=True)
    else:
        return jsonify({"response": "Invalid model selected"})

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = model.to(device)

    return get_Chat_response(question,model,tokenizer,device)

def get_Chat_response(question,model,tokenizer,device, relevance_threshold=0.4):

    with open('testing.txt', 'r', encoding='utf-8') as f:
        context = f.read()
    inputs = tokenizer.encode_plus(question, context, return_tensors='pt').to(device)
    
    tokenized_input = tokenizer(context)
    num_tokens = len(tokenized_input["input_ids"])
    max_seq_length = tokenizer.model_max_length
    print("Number of token in context : ", num_tokens)
    print("Maximum sequence length : ", max_seq_length)
    if num_tokens > max_seq_length:
        # context = context[:tokenizer.model_max_length]
        return "The context is too long to interpret..."
    
    outputs = model(**inputs)

    answer_start = torch.argmax(outputs[0])
    answer_end = torch.argmax(outputs[1]) + 1

    answer = tokenizer.convert_tokens_to_string(tokenizer.convert_ids_to_tokens(inputs['input_ids'][0][answer_start:answer_end]))

    relevance_score = calculate_relavance_score(question, context)
    print("Relevance Score:", relevance_score)
    if relevance_score < relevance_threshold:
        # generative_answer = generate_answer(question)
        return "I'm sorry, I don't understand what are you talking about"

    return answer

def calculate_relavance_score(question, context):

    # Tokenize question and context
    question_tokens = question.lower().split()
    context_tokens = context.lower().split()

    # Calculate average word embeddings for question and context
    question_embeddings = np.mean([word_vectors[word] for word in question_tokens if word in word_vectors], axis=0)
    context_embeddings = np.mean([word_vectors[word] for word in context_tokens if word in word_vectors], axis=0)

    # Calculate cosine similarity between question and context embeddings
    cosine_sim = cosine_similarity([question_embeddings], [context_embeddings])

    # Relevance score
    relevance_score = cosine_sim[0][0]

    return relevance_score

def generate_answer(question):
    tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
    model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")


    # Let's chat for 5 lines
    for step in range(5):
        # encode the new user input, add the eos_token and return a tensor in Pytorch
        new_user_input_ids = tokenizer.encode(str(question) + tokenizer.eos_token, return_tensors='pt')

        # append the new user input tokens to the chat history
        bot_input_ids = torch.cat([chat_history_ids, new_user_input_ids], dim=-1) if step > 0 else new_user_input_ids

        # generated a response while limiting the total chat history to 1000 tokens, 
        chat_history_ids = model.generate(bot_input_ids, max_length=1000, pad_token_id=tokenizer.eos_token_id)

        # pretty print last ouput tokens from bot
        return tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)



if __name__ == '__main__':
    app.run()
