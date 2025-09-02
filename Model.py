import torch
import torch.nn as nn


class RNNTextGenerator(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=512, num_layers=2, tie_embeddings=True, dropout=0.5):
        super(RNNTextGenerator, self).__init__()

        # Embedding layer
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.linear_input = nn.Linear(embedding_dim, hidden_dim)
        self.linear_output = nn.Linear(hidden_dim, vocab_size)
        self.linear_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=0) #specify Dim=0 because if 1D logit tensor in Generate Token function


    def forward(self, x, hidden=None):
        """
        x: (batch_size, seq_len) LongTensor of token indices
        hidden: tuple of (h_0, c_0) for LSTM, optional
        """

        #loop through sequence
        outputs = []
        batch_size, seq_length = x.size()

        if hidden is None:
            hidden = torch.zeros(batch_size, self.hidden_dim, device=x.device)


        embeddings = self.embedding(x)

        for i in range(seq_length):
            # Embedding lookup
            x = embeddings[:, i, :] # (batch_size, seq_len, embedding_dim)
            x = self.dropout(x)

            y = self.linear_input(x)
            z = self.linear_hidden(hidden)
            hidden = torch.tanh(y + z)

            # # RNN forward

            # Project to vocab
            logits_t = self.linear_output(hidden)  # (batch_size, vocab_size)
            outputs.append(logits_t)

        logits = torch.stack(outputs, dim=1)

        return logits, hidden

    def generateToken(self, input, hidden=None):

        if hidden is None:
            hidden = torch.zeros(self.hidden_dim)

        for token in input:
            x = self.embedding(token)
            x = self.dropout(x)

            y = self.linear_input(x)
            z = self.linear_hidden(hidden)
            hidden = torch.tanh(y + z)

        logits = self.linear_output(hidden)
        output = self.softmax(logits)

        return output