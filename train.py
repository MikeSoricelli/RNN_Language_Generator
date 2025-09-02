import torch

def train(model, train_set, optimizer, epoch):
    model.train()

    Criterion = torch.nn.CrossEntropyLoss()


    for epoch in range(epoch):
        for idx, batch in enumerate(train_set):

            # teacher forcing setup split batch into input sequences and output sequences
            x = batch[:, :-1] #all but last token
            y = batch[:, 1:] #all but first token
            logits, hidden = model(x)  # logits: (B, T, V)
            B, T, V = logits.shape
            loss = Criterion(
                logits.reshape(B * T, V),
                y.reshape(B * T).long()
            )
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
