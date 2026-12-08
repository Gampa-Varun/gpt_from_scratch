import urllib.request
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F


torch.manual_seed(1337)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 64
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_embd = 256 
n_layer = 2
n_head = 4
dropout = 0.2


if not Path("input.txt").exists():
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "input.txt"
    )


with open ("input.txt",'r',encoding='utf-8') as f:
    text = f.read()


chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda n: ''.join([itos [i] for i in n])



data = torch.tensor(encode(text), dtype=torch.long)


n = int(0.9*len(data))
train_data = data[:n]
test_data = data[n:]

train_data[:block_size+1]


def get_batch(split):
  data = train_data if split == 'train' else test_data
  ix = torch.randint(len(data)-block_size,(batch_size,))
  x = torch.stack([data[i:i+block_size] for i in ix])
  y = torch.stack([data[i+1:i+block_size+1] for i in ix])
  x,y = x.to(device),y.to(device)
  return x, y


@torch.no_grad()
def estimate_loss():
  out = {}
  m.eval()
  for split in ['train', 'test']:
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
      X,Y = get_batch(split)
      _, loss = m(X,Y)

      losses[k] = loss.item()
    
    out[split] = losses.mean()
  
  m.train()
  return out


class LayerNorm(nn.Module):
    def __init__ (self,dim):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = 1e-5

    def forward(self,x):
        mean = x.mean(dim=-1,keepdim=True)
        variance = x.var(dim=-1,keepdim=True,unbiased=False)

        x = (x - mean)/torch.sqrt(variance + self.eps)

        x= x*self.gamma + self.beta
        return x


class HeadNonLinear(nn.Module):
    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.head_size = head_size
        self.dropout = nn.Dropout(dropout)

        # Learnable polynomial coefficients
        self.b = nn.Parameter(torch.zeros(head_size))
        self.c = nn.Parameter(torch.zeros(head_size))
        self.d = nn.Parameter(torch.zeros(head_size))

        self.register_buffer(
            'tril',
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):
        B, T, C = x.shape

        key = self.key(x)      # (B, T, D)
        query = self.query(x)  # (B, T, D)
        value = self.value(x)  # (B, T, D)

        # Polynomial features
        #q2 = query.square()
        q2 = F.layer_norm(query.square(), (self.head_size,))
        #k2 = key.square()
        k2 = F.layer_norm(key.square(), (self.head_size,))

        query_poly = torch.cat([
            query,
            q2
        ], dim=-1)             # (B, T, 2D)

        key_poly = torch.cat([
            key + self.c * k2,
            self.b * key + self.d * k2
        ], dim=-1)             # (B, T, 2D)

        # Polynomial attention scores
        weights = (
            query_poly @ key_poly.transpose(-2, -1)
        ) * self.head_size**-0.5

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0, float('-inf')
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        return weights @ value


class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()

        self.key = nn.Linear(n_embd,head_size,bias=False)
        self.query = nn.Linear(n_embd,head_size,bias=False)
        self.value = nn.Linear(n_embd,head_size,bias=False)
        self.head_size = head_size
        self.dropout = nn.Dropout(dropout)

        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))

    def forward(self,x):
        B,T,C = x.shape

        key = self.key(x)
        query = self.query(x)
        value = self.value(x)

        weights = query@key.transpose(-2,-1)*self.head_size**-0.5
        weights = weights.masked_fill(self.tril[:T,:T]==0,float('-inf'))
        weights = F.softmax(weights,-1)
        weights = self.dropout(weights)

        return weights@value

class MultiHeadAttention(nn.Module):
    """ multiple heads in parallel """

    def __init__(self,head_size,num_heads):
        super().__init__()

        self.heads  = nn.ModuleList([HeadNonLinear(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd,n_embd)

        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        x= torch.cat([h(x) for h in self.heads],dim=-1)
        x = self.dropout(self.proj(x))

        return x


class FeedForward(nn.Module):
    def __init__ (self, n_embd):
        super().__init__()

        self.net = nn.Sequential(nn.Linear(n_embd,4*n_embd), nn.ReLU(), nn.Linear(4*n_embd,n_embd),nn.Dropout(dropout))

    def forward(self,x):

        return self.net(x)


class Block(nn.Module):
    def __init__ (self, n_embd,n_head):
        super().__init__()

        head_size = n_embd//n_head
        self.sa = MultiHeadAttention(head_size,n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)

    def forward(self,x):
        x = self.sa(self.ln1(x)) + x
        x = self.ffwd(self.ln2(x)) + x

        return x



class BiGramLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    # each token directly reads off the logits for the next token from a look up table
    self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
    self.position_embedding_table = nn.Embedding(block_size,n_embd)
    self.blocks = nn.Sequential(*[Block(n_embd,n_head=n_head) for _ in range(n_layer)])


    self.lm_head = nn.Linear(n_embd,vocab_size)

  def forward(self,idx,targets=None):
    B,T = idx.shape
    #idx and target are both B,T sizes tensors of integers
    tok_emb = self.token_embedding_table(idx) #B,T,embedding size
    pos_emb = self.position_embedding_table(torch.arange(T,device=device)) #T,embedding size

    x = tok_emb + pos_emb
    x = self.blocks(x) #B,T, n_embd    

    logits = self.lm_head(x) #B,T, vocab_size

    if targets is None:
      loss = None

    else:


      B,T,C = logits.shape

      logits = logits.view(B*T,C)
      targets = targets.view(B*T)

      loss = F.cross_entropy(logits,targets) # targets are converted to one hot vector making it B,T,C

    return logits, loss

  def generate(self,idx,max_new_tokens):

    for _ in range(max_new_tokens):

      idx_cond = idx[:,-block_size:] #B,T

      logits,loss = self(idx_cond)

      logits = logits[:,-1,:] # from B,T,C to B,C (taking the values in the last of T dimension)

      probabilities = F.softmax(logits,dim=1) #Get softmax probabilities - B,C need probabilities in C dimension

      #choose from the probabilities in the C dimension
      idx_next = torch.multinomial(probabilities,num_samples=1) #(B,1)

      #concatenate to generate the next idx
      idx = torch.cat((idx,idx_next),dim=1) #(B,T+1)

    return idx




m = BiGramLanguageModel()
m = m.to(device)

optimizer = torch.optim.AdamW(m.parameters(),lr=learning_rate)


for iter in range(max_iters):

  xb, yb = get_batch('train')

  if iter%eval_interval == 0:
    losses = estimate_loss()
    print(f"step: {iter}: train loss {losses['train']:.4f}, test loss {losses['test']:.4f}")


  logits, loss = m(xb, yb)

  optimizer.zero_grad(set_to_none=True)

  loss.backward()

  optimizer.step()


@torch.no_grad()
def inspect_coefficients(model):
    for i, block in enumerate(model.blocks):
        print(f"\nLayer {i + 1}")

        for j, head in enumerate(block.sa.heads):
            if isinstance(head, HeadNonLinear):
                print(
                    f"Head {j + 1}: "
                    f"b={head.b.abs().mean().item():.5f}, "
                    f"c={head.c.abs().mean().item():.5f}, "
                    f"d={head.d.abs().mean().item():.5f}"
                )

inspect_coefficients(m)

# print(decode(m.generate( torch.zeros((1,1),dtype=torch.long,device=device),max_new_tokens=1000)[0].tolist()))