import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import random
import math
import nltk
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
import re

nltk.download('stopwords', quiet=True)
nltk.download('rslp', quiet=True)
stop_words = set(stopwords.words('portuguese'))
stemmer = RSLPStemmer()

# camda 1

try:
    df = pd.read_csv('dataset_reviews.csv')
    textos_treino = df['texto'].tolist()
    labels_treino = df['sentimento'].tolist()
except:
    textos_treino = [
        "O sistema está travando demais, isso é um absurdo, perdi horas de trabalho!",
        "Erro crítico no faturamento, nada funciona, estou perdendo vendas.",
        "Como faço para exportar o relatório para Excel?",
        "Preciso de uma ajuda simples para resetar minha senha de acesso.",
        "Tudo funcionando perfeitamente, muito obrigado pelo suporte rápido!"
    ]
    labels_treino = [-1, -1, 0, 0, 1]

def pre_processar(texto):
    """Realiza o pré-processamento exigido: tokenização básica e remoção de stop words [cite: 18]"""
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = re.sub(r'[^\w\s]', '', texto) # Remove pontuação
    tokens = texto.split()
    tokens_limpos = [stemmer.stem(word) for word in tokens if word not in stop_words]
    return " ".join(tokens_limpos)

textos_limpos = [pre_processar(t) for t in textos_treino]

vectorizer = TfidfVectorizer()
X_treino = vectorizer.fit_transform(textos_limpos)

modelo_nb = MultinomialNB()
modelo_nb.fit(X_treino, labels_treino)

def analisar_sentimento_ticket(texto):
    """
    Retorna a probabilidade do texto pertencer à classe -1 (Negativo/Irritado).
    """
    texto_limpo = pre_processar(texto)
    vec = vectorizer.transform([texto_limpo])
    probabilidades = modelo_nb.predict_proba(vec)[0]
    
    idx_negativo = list(modelo_nb.classes_).index(-1)
    prob_irritado = probabilidades[idx_negativo]
    return prob_irritado


# Camada 2

prob_irritacao = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'irritacao') 
tempo_espera = ctrl.Antecedent(np.arange(0, 73, 1), 'tempo_espera')    
prioridade = ctrl.Consequent(np.arange(0, 11, 1), 'prioridade')        

prob_irritacao.automf(3, names=['baixa', 'media', 'alta'])
tempo_espera.automf(3, names=['curto', 'medio', 'longo'])
prioridade.automf(3, names=['baixa', 'media', 'alta'])

regra1 = ctrl.Rule(prob_irritacao['alta'] | tempo_espera['longo'], prioridade['alta'])
regra2 = ctrl.Rule(prob_irritacao['media'] & tempo_espera['medio'], prioridade['media'])
regra3 = ctrl.Rule(prob_irritacao['baixa'] & tempo_espera['curto'], prioridade['baixa'])
regra4 = ctrl.Rule(prob_irritacao['alta'] & tempo_espera['curto'], prioridade['media'])

controlador = ctrl.ControlSystem([regra1, regra2, regra3, regra4])
simulador_fuzzy = ctrl.ControlSystemSimulation(controlador)

def calcular_prioridade_final(prob_irr, tempo):
    simulador_fuzzy.input['irritacao'] = float(prob_irr)
    simulador_fuzzy.input['tempo_espera'] = float(tempo)
    simulador_fuzzy.compute()
    return simulador_fuzzy.output['prioridade']


# camda 3 Otimização 
# tecnicos
tecnicos = ["Janice", "Geison", "Leticia"]

def calcular_custo_alocacao(alocacao, tickets):
    """
    Função objetivo: Calcula o custo da distribuição atual. 
    O objetivo é minimizar o desequilíbrio da soma das prioridades entre os técnicos.
    """
    carga_tecnicos = {t: 0 for t in tecnicos}
    for i, idx_tec in enumerate(alocacao):
        carga_tecnicos[tecnicos[idx_tec]] += tickets[i]['prioridade_calculada']
    
    return np.var(list(carga_tecnicos.values()))

def otimizar_escalonamento_sa(tickets, iteracoes=1000, temp_inicial=100.0, resfriamento=0.95):
    """
    Resolve o problema de escalonamento utilizando Simulated Annealing[cite: 24, 44].
    """
    num_tickets = len(tickets)
    num_tecnicos = len(tecnicos)
    
    estado_atual = [random.randint(0, num_tecnicos - 1) for _ in range(num_tickets)]
    custo_atual = calcular_custo_alocacao(estado_atual, tickets)
    
    melhor_estado = list(estado_atual)
    melhor_custo = custo_atual
    temp = temp_inicial
    
    for i in range(iteracoes):
        novo_estado = list(estado_atual)
        
        # troca aleatoriamente o técnico de um ticket
        idx_ticket = random.randint(0, num_tickets - 1)
        novo_estado[idx_ticket] = random.randint(0, num_tecnicos - 1)
        
        novo_custo = calcular_custo_alocacao(novo_estado, tickets)
        delta = novo_custo - custo_atual
        
        
        if delta < 0 or random.random() < math.exp(-delta / temp):
            estado_atual = novo_estado
            custo_atual = novo_custo
            
            if custo_atual < melhor_custo:
                melhor_estado = list(estado_atual)
                melhor_custo = custo_atual
                
        temp *= resfriamento
        
    return melhor_estado

if __name__ == "__main__":
    print("--- INICIANDO SISTEMA INTELIGENTE N2 ---")
    
    # fila de chamados reais aguardando triagem
    backlog_tickets = [
        {"id": "TK001", "texto": "O banco de dados parou, erro grave, ninguém acessa!", "tempo_horas": 2},
        {"id": "TK002", "texto": "Dúvida sobre como usar o filtro na tela.", "tempo_horas": 48},
        {"id": "TK003", "texto": "Processo travado, estou irritado com essa lentidão.", "tempo_horas": 12},
        {"id": "TK004", "texto": "Poderiam criar um usuário para um novo colaborador?", "tempo_horas": 5},
        {"id": "TK005", "texto": "A página não carrega, erro 500 no servidor inteiro.", "tempo_horas": 24}
    ]
    
    print("\n[Camadas I e II] Processando PLN e Regras Fuzzy...")
    for t in backlog_tickets:
        # camada I
        t['prob_irritado'] = analisar_sentimento_ticket(t['texto'])
        
        # camada 
        t['prioridade_calculada'] = calcular_prioridade_final(t['prob_irritado'], t['tempo_horas'])
        
        print(f"Ticket {t['id']} | Prob. Irritação: {t['prob_irritado']:.2f} | Espera: {t['tempo_horas']}h -> Prioridade: {t['prioridade_calculada']:.2f}")

    print("\n[Camada III] Executando Simulated Annealing para Escalonamento...")
    melhor_distribuicao = otimizar_escalonamento_sa(backlog_tickets)
    
    # resultado da otimização
    carga_final = {t: [] for t in tecnicos}
    for i, idx_tec in enumerate(melhor_distribuicao):
        nome_tec = tecnicos[idx_tec]
        carga_final[nome_tec].append((backlog_tickets[i]['id'], backlog_tickets[i]['prioridade_calculada']))
        
    print("\n--- RESULTADO DA ALOCAÇÃO ---")
    for tecnico, chamados in carga_final.items():
        soma_prioridade = sum([p for _, p in chamados])
        nomes_tickets = [tk for tk, _ in chamados]
        print(f"Técnico: {tecnico} | Carga Total de Prioridade: {soma_prioridade:.2f} | Tickets: {nomes_tickets}")