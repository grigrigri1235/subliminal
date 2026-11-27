# papers/

The PDFs were removed from the working tree to keep the repo small. They are in git history:

```bash
git show 8e997de:papers/<file>.pdf > /tmp/<file>.pdf
```

| File | Title | Authors | Link |
|---|---|---|---|
| `subliminal_learning.pdf` | Subliminal Learning: Language models transmit behavioral traits via hidden signals in data | Cloud, Le, Chua, Betley, Sztyber-Betley, Hilton, Marks, Evans | [arXiv:2507.14805](https://arxiv.org/abs/2507.14805) |
| `token_entanglement.pdf` | Token Entanglement in Subliminal Learning | Zur, Ying, Loftus, Sahin, Yu, Quirke, Rott Shaham, Shapira, Orgad, Bau | not found in PDF metadata (search the title) |
| `comments_and_extensions.pdf` | Comments & Extensions of Subliminal Learning | Jiang, Nagashima, Miyamoto | not found in PDF metadata (search the title) |
| `layer.pdf` | Layer by Layer: Uncovering Hidden Representations in Language Models | Skean, Arefin, Zhao, Patel, Naghiyev, LeCun, Shwartz-Ziv | [arXiv:2502.02013](https://arxiv.org/abs/2502.02013) |

`subliminal_learning.pdf` is the source of the MNIST toy setup used throughout `src/experiments/`.
`token_entanglement.pdf` is the basis of the teammates' "Topic B" (subliminal prompting) work.
