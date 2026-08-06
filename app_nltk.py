import streamlit as st
import nltk

# Configuração da página do Streamlit
st.set_page_config(page_title="Demonstração NLTK (Português)", layout="centered")

# Modifique apenas esta função no início do seu arquivo Streamlit:
@st.cache_resource
def baixar_recursos_nltk():
    # Adicionados os pacotes necessários para o reconhecimento de entidades (NER)
    pacotes = [
        "punkt", 
        "punkt_tab", 
        "mac_morpho", 
        "floresta", 
        "rslp", 
        "maxent_ne_chunker_tab", 
        "words"
    ]
    for pacote in pacotes:
        try:
            # Verifica se o recurso já está instalado localmente
            if "punkt" in pacote:
                nltk.data.find(f"tokenizers/{pacote}")
            elif "chunker" in pacote:
                nltk.data.find(f"chunkers/{pacote}")
            else:
                nltk.data.find(pacote)
        except LookupError:
            nltk.download(pacote, quiet=True)

baixar_recursos_nltk()

from nltk.corpus import mac_morpho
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

# Botões de Opção (Radio Buttons) para selecionar a funcionalidade
opcoes = {
    "Sentenciação do Texto": "sent",
    "Tokens (Palavras)": "token",
    "Tags de cada Token (POS Tagging - Padrão MacMorpho)": "tag",
    "Chunkings (Sintagmas Nominais Básicos)": "chunk",
    "Lematização (Nota: Limitação Nativa do NLTK)": "lemma",
    "Stemming (Stemmer RSLP - Nativo PT)": "stem",
    "Entidades Nomeadas (Extração de Entidades)": "ner"
}

funcionalidade_selecionada = st.radio(
    "Selecione a funcionalidade do NLTK para visualizar:",
    options=list(opcoes.keys())
)

# Processamento dos resultados baseado no texto atual
resultados = {
    "sent": "", "token": "", "tag": "", 
    "chunk": "", "lemma": "", "stem": "", "ner": ""
}

if texto.strip():
    try:
        # 1. Sentenciação
        sentencas = nltk.sent_tokenize(texto, language='portuguese')
        resultados["sent"] = "\n---\n".join(sentencas)

        # 2. Tokenização de palavras
        tokens = nltk.word_tokenize(texto, language='portuguese')
        resultados["token"] = str(tokens)

        # 3. Tags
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

        # 5. Lemmatizer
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

        # 7. Entidades Nomeadas
        ner_list = []
        for s in sentencas:
            tokens_s = nltk.word_tokenize(s, language='portuguese')
            tags_s = etiquetador_pt.tag(tokens_s) if etiquetador_pt else []
            ne_tree = nltk.ne_chunk(tags_s)
            ner_list.append(str(ne_tree))
        resultados["ner"] = "\n\n".join(ner_list)

    except Exception as e:
        st.error(f"Ocorreu um erro ao processar o texto: {str(e)}")
else:
    st.warning("Por favor, digite algum texto na caixa acima.")

# Caixa de Saída - Mostra o resultado da opção selecionada automaticamente
st.markdown("### 📋 Resultado da Funcionalidade Selecionada:")
chave_opcao = opcoes[funcionalidade_selecionada]
st.text_area(
    label="Resultado", 
    value=resultados.get(chave_opcao, ""), 
    height=250, 
    disabled=True, 
    label_visibility="collapsed"
)
