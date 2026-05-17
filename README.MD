# N2 - Sistema Inteligente: Triagem de Helpdesk

## Alunos
* Henrique Maia
* Joao Izidoro
* Joao Menna
* Nicolas Borges
* Ricardo Gabriel

---

## Camadas 

Nosso sistema simula a inteligência de um coordenador de Helpdesk (Suporte de TI), dividido em 3 etapas (camadas):

* **Camada I: (PLN + Naive Bayes)**
  O sistema pega o texto que o cliente escreveu no chamado, limpa as palavras inúteis (preposições, pontuação) e corta as palavras até a raiz. Depois, a IA (Naive Bayes) lê esse texto e calcula a probabilidade de o cliente estar irritado/negativo com base no que aprendeu do nosso banco de dados.

* **Camada II: (Lógica Fuzzy)**
  Não basta o cliente estar irritado; o tempo que ele está esperando também importa. Essa camada cruza essas duas informações (Nível de Irritação X Horas na Fila) usando Regras Fuzzy (ex: "SE está muito irritado E esperando há muito tempo, ENTÃO prioridade é alta"). O resultado é uma nota de prioridade de 0 a 10.

* **Camada III: (Simulated Annealing)**
  Agora que cada ticket tem uma nota de prioridade, o sistema precisa entregar esses chamados para os técnicos (Janice, Geison e Leticia). Usando o algoritmo de otimização *Simulated Annealing*, o sistema testa várias combinações até encontrar a distribuição mais justa possível, garantindo que nenhum técnico fique sobrecarregado só com problemas críticos enquanto outro fica com tarefas simples.

---

# Resultado 

<img src="Resultado/Resultado.png" alt="Print da Tela" style="max-width: 100%;">

---

## Dependências e Instalação

As seguintes bibliotecas são necessárias para rodar o projeto:
* `pandas` 
* `numpy`
* `scikit-learn`
* `scikit-fuzzy`
* `nltk`
* `networkx`
* `packaging`

### 1. Instalação das bibliotecas
Abra o terminal do seu ambiente e execute o comando abaixo para instalar tudo o que é necessário de uma vez só:

```powershell
py -m pip install pandas numpy scikit-learn scikit-fuzzy nltk networkx packaging
