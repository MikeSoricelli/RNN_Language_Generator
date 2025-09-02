from text_cleaner import text_cleaner
import argparse
from Byte_Pair_Tokenizer import tokenize
import torch
import os
import torch.utils.data.dataloader
import math
from train import train
from Model import RNNTextGenerator

import random

SEQUENCE_LENGTH = 50
BATCH_SIZE = 16


def main(fileName, userInput, genLength):


    device = torch.device("cuda" if torch.cuda.is_available()
                          else "cpu" if torch.backends.mps.is_available()
    else "cpu")


    file = open(fileName, 'r')
    text = file.read()
    tokens, merge_tokens = tokenize(text, 500)
    print(len(tokens))


    unique_tokens = set(merge_tokens)
    unique_tokens.add("<PAD>")
    unique_tokens.add("<UNK>")

    # Build vocab dictionary
    vocab = {token: idx for idx, token in enumerate(unique_tokens)}

    for token in tokens:
        if token not in vocab:
            print(token)


    ids = [vocab.get(token) if vocab.get(token) is not None else vocab.get("<UNK>") for token in tokens]


    sequences = []

    for i in range(int(len(ids) / SEQUENCE_LENGTH)):
        sequences.append(ids[i*SEQUENCE_LENGTH:i*SEQUENCE_LENGTH + SEQUENCE_LENGTH])

    for sequence in sequences:
        if len(sequence) < SEQUENCE_LENGTH:
            while len(sequence) < SEQUENCE_LENGTH:
                sequence.append(vocab.get("<PAD>"))

    id_list = torch.tensor(ids)

    print(id_list)

    sequences = torch.tensor(sequences)
    print(sequences.shape)

    number_of_batches = math.ceil(len(sequences) / BATCH_SIZE)

    empty_batches = number_of_batches * BATCH_SIZE - len(sequences)

    if empty_batches > 0:
        pad_token_list = [vocab.get("<PAD>")] * SEQUENCE_LENGTH * empty_batches
        pad_token_list = torch.tensor(pad_token_list)
        pad_token_list = pad_token_list.view(empty_batches, SEQUENCE_LENGTH)
        sequences = torch.cat([sequences, pad_token_list], dim=0)


    train_data = sequences.view(number_of_batches, BATCH_SIZE, SEQUENCE_LENGTH)

    RNN = RNNTextGenerator(len(vocab))

    RNN.to(device)

    train_data = train_data.to(device)

    epochs = 100

    optimizer = torch.optim.Adam(RNN.parameters(), lr=0.001)

    train(RNN, train_data, optimizer, epochs)



    substring = ""

    userText = list(userInput)

    subtokens = []

    for token in merge_tokens:
        subtokens = []
        for i, text in enumerate(userText):
            if not (i >= (len(userText) - 1)):
                substring += userText[i]
                subtokens.append(text)
                substring = ""
                for subtoken in subtokens:
                    substring += subtoken
                if substring == token:
                    userText[i + 1 - len(token)] = token
                    if i == (len(userText) - 1):
                        userText = userText[:i + 2 - len(token)]
                    else:
                        userText = userText[:i + 2 - len(token)] + userText[i + 1:]
                    subtokens = []
                elif len(subtokens) == len(token):
                    subtokens = subtokens[1:]

    userTokenIds = [vocab.get(token) for token in userText]

    print(userTokenIds)

    ## run inference with user Token IDs

    userTokenIds = torch.tensor(userTokenIds)

    generatedTokenIds = []

    p = 0.8
    for i in range(genLength):
        output = RNN.generateToken(userTokenIds)

        torch.sort(output)

        # top p based sampling
        samples = []
        while p > 0:
            tokenId = torch.argmax(output, dim=-1).item()
            samples.append(tokenId)
            p = p - output[tokenId].item()
            output[tokenId] = 0

        sampleId = random.choice(samples)
        generatedTokenIds.append(sampleId)
        p = 0.8



    ## use vocab to parse output

    generatedText = userInput
    for i in range(len(generatedTokenIds)):
        generatedText += list(vocab.keys())[list(vocab.values()).index(generatedTokenIds[i])]

    print(generatedText)








if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('fileName', type=str, help='The file to be cleaned')
    parser.add_argument('userInput', type=str, help='The user input text')
    parser.add_argument('genLength', type=int, help='The length of the generated text')
    args = parser.parse_args()
    main(args.fileName, args.userInput, args.genLength)