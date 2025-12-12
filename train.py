import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from model import NeuralNet

import re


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


def build_vocabulary(intents_data):
    all_words = []
    tags = []
    xy = []

    for intent in intents_data["intents"]:
        tag = intent["tag"]
        tags.append(tag)
        for pattern in intent["patterns"]:
            tokens = tokenize(pattern)
            all_words.extend(tokens)
            xy.append((tokens, tag))

    all_words = sorted(set(all_words))
    tags = sorted(set(tags))
    return all_words, tags, xy


class ChatDataset(Dataset):
    def __init__(self, x_train, y_train):
        self.n_samples = len(x_train)
        self.x_data = x_train
        self.y_data = y_train

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.n_samples


def main():
    with open("intents.json", "r", encoding="utf-8") as f:
        intents = json.load(f)

    all_words, tags, xy = build_vocabulary(intents)

    x_train = []
    y_train = []

    for (pattern_tokens, tag) in xy:
        bag = bag_of_words(pattern_tokens, all_words)
        x_train.append(bag)
        label = tags.index(tag)
        y_train.append(label)

    x_train = np.array(x_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int64)

    input_size = x_train.shape[1]
    hidden_size = 32
    output_size = len(tags)
    learning_rate = 0.001
    num_epochs = 1200
    batch_size = 8

    dataset = ChatDataset(x_train, y_train)
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuralNet(input_size, hidden_size, output_size).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        for (words, labels) in train_loader:
            words = words.to(device)
            labels = labels.to(device)

            outputs = model(words)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 100 == 0:
            print(f"Эпоха {epoch + 1}/{num_epochs}, потери: {loss.item():.4f}")

    print(f"Финальные потери: {loss.item():.4f}")

    data = {
        "model_state": model.state_dict(),
        "input_size": input_size,
        "hidden_size": hidden_size,
        "output_size": output_size,
        "all_words": all_words,
        "tags": tags
    }

    FILE = "data.pth"
    torch.save(data, FILE)
    print(f"Обучение завершено. Файл сохранён: {FILE}")


if __name__ == "__main__":
    main()
