import streamlit as st
import nltk
import re
from collections import Counter

# Configuração da página do Streamlit
st.set_page_config(page_title="Demonstração NLTK (Português)", layout="centered")

# Baixa os pacotes necessários para o Português (Executa apenas uma vez)
@st.cache_resource
def baixar_recursos_nltk():
    pacotes = [
        "punkt", 
        "punkt_tab", 
        "mac_morpho", 
        "floresta", 
        "rslp", 
        "maxent_ne_chunker_tab", 
        "words",
        "stopwords"  # Adicionado para limpar o gráfico de palavras frequentes
    ]
    for pacote in pacotes:
        try:
            if "punkt" in pacote:
                nltk.data.find(f"tokenizers/{pacote}")
            elif "chunker" in pacote:
                nltk.data.find(f"chunkers/{pacote}")
            else:
                nltk.data.find(pacote)
        except LookupError:
            nltk.download(pacote, quiet=True)

baixar_recursos_nltk()

from nltk.corpus import mac_morpho, stopwords
from nltk.stem.rslp import RSLPStemmer

# Treina o etiquetador em português e salva em cache para carregar instantaneamente
@st.cache_resource
def treinar_etiquetador():
    try:
        sentencas_treino = mac_morpho.tagged_sents()
        tagger_padrao = nltk.DefaultTagger('N')
        return nltk.UnigramTagger(sentencas_treino, backoff=tagger_padrao)
    except Exception as e:
        st.error(f"Erro ao carregar modelo de treino: {e}")
        return None

etiquetador_pt = treinar_etiquetador()

# Título da Aplicação
st.title("🤖 Demonstração de Funcionalidades NLTK")
st.subheader("Processamento de Linguagem Natural em Português")

# Caixa de Texto de Entrada
texto_padrao = "O presidente do Brasil visitou São Paulo na segunda-feira. Ele fez um excelente discurso para os cidadãos paulistas."
texto = st.text_area("Digite ou cole seu texto em Português abaixo:", value=texto_padrao, height=150)

# Inicializa as variáveis de resultados
resultados = {
    "sent": "", "token": "", "tag": "", 
    "chunk": "", "lemma": "", "stem": "", "ner": ""
}
entidades_coloridas = []

if texto.strip():
    try:
        # 1. Sentenciação
        sentencas = nltk.sent_tokenize(texto, language='portuguese')
        resultados["sent"] = "\n---\n".join(sentencas)

        # 2. Tokenização de palavras
        tokens = nltk.word_tokenize(texto, language='portuguese')
        resultados["token"] = str(tokens)

        # 3. Tags (POS Tagging)
        tags_texto = etiquetador_pt.tag(tokens) if etiquetador_pt else []
        resultados["tag"] = str(tags_texto)

        # 4. Chunking
        gramatica = r"NP: {<ART>?<PROADJ>?<PCP>?<N>+}"
        cp = nltk.RegexpParser(gramatica)
        chunks = []
        for s in sentencas:
            tokens_s = nltk.word_tokenize(s, language='portuguese')
            tags_s = etiquetador_pt.tag(tokens_s) if etiquetador_pt else []
            chunks.append(str(cp.parse(tags_s)))
        resultados["chunk"] = "\n\n".join(chunks)

        # 5. Lemmatizer (Fallback descritivo)
        resultados["lemma"] = (
            "Aviso: O NLTK não possui um lematizador nativo robusto para o português.\n"
            "Para lematização real em português, recomenda-se integrar ferramentas como o Spacy (pt_core_news_sm).\n\n"
            "Exemplo simulado de fallback (Apenas minúsculas):\n" + 
            "\n".join([f"{t} -> {t.lower()}" for t in tokens if t.isalpha()])
        )

        # 6. Stemmer (RSLP)
        stemmer = RSLPStemmer()
        stems = [f"{t} -> {stemmer.stem(t)}" for t in tokens if t.isalpha()]
        resultados["stem"] = "\n".join(stems)

        # 7. Entidades Nomeadas (Processamento estruturado)
        ner_list = []
        for s in sentencas:
            tokens_s = nltk.word_tokenize(s, language='portuguese')
            tags_s = etiquetador_pt.tag(tokens_s) if etiquetador_pt else []
            ne_tree = nltk.ne_chunk(tags_s)
            ner_list.append(str(ne_tree))
            
            # Captura termos capitalizados em sequência para destacar visualmente na tela
            for chunk in ne_tree:
                if hasattr(chunk, 'label'):
                    entidade_nome = " ".join([c[0] for c in chunk.leaves()])
                    entidades_coloridas.append((entidade_nome, chunk.label()))
                elif chunk[1] == 'NPROP': # Tratamento extra para o MacMorpho (Nomes Próprios)
                    entidades_coloridas.append((chunk[0], "ENTIDADE"))

        resultados["ner"] = "\n\n".join(ner_list)

        # ---- GERAÇÃO DO GRÁFICO DE BARRAS ----
        st.markdown("### 📊 Palavras Mais Frequentes no Texto")
        # Filtra pontuações e Stopwords (artigos, preposições, etc.)
        palavras_ignoradas = set(stopwords.words('portuguese'))
        tokens_limpos = [t.lower() for t in tokens if t.isalpha() and t.lower() not in palavras_ignoradas]
        
        if tokens_limpos:
            contagem = Counter(tokens_limpos).most_common(10)
            palabras, frequencias = zip(*contagem)
            # Renderiza o gráfico de barras diretamente no Streamlit
            st.bar_chart(data=dict(zip(palabras, frequencias)), x_label="Palavras", y_label="Frequência")
        else:
            st.info("Digite um texto mais longo para gerar estatísticas de palavras.")

    except Exception as e:
        st.error(f"Ocorreu um erro ao processar o texto: {str(e)}")
else:
    st.warning("Por favor, digite algum texto na caixa acima.")

# Interface dos Botões de Opção (Radio Buttons)
opcoes = {
    "Sentenciação do Texto": "sent",
    "Tokens (Palavras)": "token",
    "Tags de cada Token (POS Tagging)": "tag",
    "Chunkings (Sintagmas Nominais)": "chunk",
    "Lematização (Lemma)": "lemma",
    "Stemming (Stemmer RSLP)": "stem",
    "Entidades Nomeadas (NER)": "ner"
}

st.markdown("---")
funcionalidade_selecionada = st.radio(
    "Selecione a funcionalidade do NLTK para visualizar:",
    options=list(opcoes.keys())
)

# Caixa de Saída Customizada (Alto Contraste)
st.markdown("### 📋 Resultado da Funcionalidade Selecionada:")
chave_opcao = opcoes[funcionalidade_selecionada]

# Tratamento visual especial para a aba de Entidades Nomeadas (NER)
if chave_opcao == "ner" and entidades_coloridas:
    st.markdown("#### ✨ Entidades Detectadas em Destaque:")
    # Remove duplicatas mantendo a ordem
    entidades_unicas = list(dict.fromkeys(entidades_coloridas))
    
    # Renderiza tags coloridas simuladas usando markdown HTML
    html_str = ""
    for termo, tipo in entidades_unicas:
        html_str += f'<span style="background-color: #1f77b4; color: white; padding: 2px 6px; border-radius: 4px; margin-right: 5px; display: inline-block; margin-bottom: 5px;">📍 <b>{termo}</b> <small>({tipo})</small></span> '
    st.markdown(html_str, unsafe_allow_html=True)
    
    st.markdown("#### 📂 Árvore Sintática da Entidade (Estrutura Bruta):")

# Usa st.code em vez de text_area para garantir contraste preto/cinza-escuro com fontes claras legíveis
st.code(resultados.get(chave_opcao, ""), language="text", wrap_lines=True)
