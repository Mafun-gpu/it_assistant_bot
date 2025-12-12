import json
import random
import re
import datetime

import numpy as np
import torch
import telebot

from model import NeuralNet


# ========= Настройки =========

BOT_TOKEN = "8571770600:AAFiyIrsFNxFHSrD4k314yR1yiVKohAUSe8"

CONFIDENCE_THRESHOLD = 0.75  # порог уверенности сети
UNKNOWN_LOG_FILE = "logs_unknown.txt"


# ========= NLP-вспомогательные функции =========

def tokenize(sentence: str):
    sentence = sentence.lower()
    tokens = re.findall(r"[а-яёa-z0-9]+", sentence)
    return tokens


def bag_of_words(tokens, all_words):
    tokens = [w.lower() for w in tokens]
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, w in enumerate(all_words):
        if w in tokens:
            bag[idx] = 1.0
    return bag


# ========= Загрузка модели и данных =========

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("intents.json", "r", encoding="utf-8") as f:
    intents = json.load(f)

FILE = "data.pth"
data = torch.load(FILE, map_location=device)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

bot = telebot.TeleBot(BOT_TOKEN)


# ========= Вспомогательные функции для бота =========

def get_intent_by_tag(tag_value: str):
    for intent in intents["intents"]:
        if intent["tag"] == tag_value:
            return intent
    return None


def log_unknown_message(text: str, predicted_tag: str, confidence: float):
    try:
        with open(UNKNOWN_LOG_FILE, "a", encoding="utf-8") as f:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{timestamp}] текст=\"{text}\" | предсказанный_тег=\"{predicted_tag}\" | уверенность={confidence:.4f}\n")
    except Exception:
        # Логирование не критично для работы бота, поэтому без падения
        pass


# ========= Обработчики сообщений =========

@bot.message_handler(commands=["start", "help"])
def send_welcome(message):
    text = (
        "Привет! Я IT-Ассистент 🤖\n\n"
        "Задавай вопросы про программирование, базы данных, сети, Git, операционные системы и другие темы.\n"
        "Примеры:\n"
        "- что такое программирование\n"
        "- чем отличается фронтенд от бэкенда\n"
        "- что такое база данных\n"
        "- что такое git\n\n"
        "Если я чего-то не знаю, можешь переформулировать вопрос — или добавить новые примеры в мой JSON и переобучить меня."
    )
    bot.reply_to(message, text)


@bot.message_handler(content_types=["text"])
def handle_message(message):
    sentence = message.text
    tokens = tokenize(sentence)
    X = bag_of_words(tokens, all_words)
    X = torch.from_numpy(X).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(X)
        probabilities = torch.softmax(output, dim=1)
        prob, predicted = torch.max(probabilities, dim=1)
        tag = tags[predicted.item()]
        confidence = prob.item()

    if confidence >= CONFIDENCE_THRESHOLD:
        intent = get_intent_by_tag(tag)
        if intent is not None:
            answer = random.choice(intent["responses"])
            bot.reply_to(message, answer)
            return

    # Если уверенность низкая или тег не найден — используем intent "unknown" + логируем
    log_unknown_message(sentence, tag, confidence)

    unknown_intent = get_intent_by_tag("unknown")
    if unknown_intent is not None:
        answer = random.choice(unknown_intent["responses"])
        bot.reply_to(message, answer)
    else:
        bot.reply_to(
            message,
            "Я пока не уверен в ответе на этот вопрос 🤔\n"
            "Попробуй переформулировать или сделать вопрос более конкретным."
        )


# ========= Запуск бота =========

if __name__ == "__main__":
    print("Бот запущен. Нажми Ctrl+C, чтобы остановить.")
    bot.infinity_polling()
