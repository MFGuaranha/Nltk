import streamlit as st
import nltk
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
        "stopwords"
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

# Treina o etiquetador em português e salva em cache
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

# 1. Caixa de Texto de Entrada
texto_padrao = "O presidente do Brasil visitou São Paulo na segunda-feira. Ele fez um excelente discurso para os cidadãos paulistas."
texto = st.text_area("Digite ou cole seu texto em Português abaixo:", value=texto_padrao, height=150)

# Inicializa variáveis no estado da sessão (Session State) para controlar o clique do botão
if "processado" not in st.session_state:
    st.session_state.processado = False
    st.session_state.resultados = {}
    st.session_state.entidades_coloridas = []
    st.session_state.tokens_grafico = []

# 2. Botão Processar Texto (Logo abaixo da caixa de texto)
if st.button("Processar Texto", type="primary"):
    if texto.strip():
        try:
            # 1. Sentenciação
            sentencas = nltk.sent_tokenize(texto, language='portuguese')
            st.session_state.resultados["sent"] = "\n---\n".join(sentencas)

            # 2. Tokenização de palavras
            tokens = nltk.word_tokenize(texto, language='portuguese')
            st.session_state.resultados["token"] = str(tokens)

            # 3. Tags (POS Tagging)
            tags_texto = etiquetador_pt.tag(tokens) if etiquetador_pt else []
            st.session_state.resultados["tag"] = str(tags_texto)

            # 4. Chunking
            gramatica = r"NP: {<ART>?<PROADJ>?<PCP>?<N>+}"
            cp = nltk.RegexpParser(gramatica)
            chunks = []
            for s in sentencas:
                tokens_s = nltk.word_tokenize(s, language='portuguese')
                tags_s = etiquetador_pt.tag(tokens_s) if etiquetador_pt else []
                chunks.append(str(cp.parse(tags_s)))
            st.session_state.resultados["chunk"] = "\n\n".join(chunks)

            # 5. Lemmatizer (Fallback descritivo)
            st.session_state.resultados["lemma"] = (
                "Aviso: O NLTK não possui um lematizador nativo robusto para o português.\n"
                "Para lematização real em português, recomenda-se integrar ferramentas como o Spacy (pt_core_news_sm).\n\n"
                "Exemplo simulado de fallback (Apenas minúsculas):\n" + 
                "\n".join([f"{t} -> {t.lower()}" for t in tokens if t.isalpha()])
            )

            # 6. Stemmer (RSLP)
            stemmer = RSLPStemmer()
            stems = [f"{t} -> {stemmer.stem(t)}" for t in tokens if t.isalpha()]
            st.session_state.resultados["stem"] = "\n".join(stems)

            # 7. Entidades Nomeadas (NER)
            ner_list = []
            entidades_temp = []
            for s in sentencas:
                tokens_s = nltk.word_tokenize(s, language='portuguese')
                tags_s = etiquetador_pt.tag(tokens_s) if etiquetador_pt else []
                ne_tree = nltk.ne_chunk(tags_s)
                ner_list.append(str(ne_tree))
                
                for chunk in ne_tree:
                    if hasattr(chunk, 'label'):
                        entidade_nome = " ".join([c for c in chunk.leaves()])
                        entidades_temp.append((entidade_nome, chunk.label()))
                    elif chunk == 'NPROP':
                        entidades_temp.append((chunk, "ENTIDADE"))

            st.session_state.resultados["ner"] = "\n\n".join(ner_list)
            st.session_state.entidades_coloridas = entidades_temp

            # Guarda os tokens limpos para o gráfico
            palavras_ignoradas = set(stopwords.words('portuguese'))
            st.session_state.tokens_grafico = [t.lower() for t in tokens if t.isalpha() and t.lower() not in palavras_ignoradas]

            st.session_state.processado = True
            st.success("Texto processado com sucesso! Escolha as opções abaixo para ver os resultados.")

        except Exception as e:
            st.error(f"Ocorreu um erro ao processar o texto: {str(e)}")
    else:
        st.warning("Por favor, digite algum texto na caixa acima antes de processar.")
        st.session_state.processado = False

# Só renderiza as opções e resultados se o usuário já tiver clicado em Processar
if st.session_state.processado:
    
    # 3. Botões de Seleção das Funcionalidades (Logo abaixo do botão de processar)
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

    # 4. Caixa de Resultados (Fundo escuro nativo de alto contraste)
    st.markdown("### 📋 Resultado da Funcionalidade Selecionada:")
    chave_opcao = opcoes[funcionalidade_selecionada]

    # Destaque em cores caso seja a aba NER
    if chave_opcao == "ner" and st.session_state.entidades_coloridas:
        st.markdown("#### ✨ Entidades Detectadas em Destaque:")
        entidades_unicas = list(dict.fromkeys(st.session_state.entidades_coloridas))
        html_str = ""
        for termo, tipo in entidades_unicas:
            html_str += f'<span style="background-color: #1f77b4; color: white; padding: 2px 6px; border-radius: 4px; margin-right: 5px; display: inline-block; margin-bottom: 5px;">📍 <b>{termo}</b> <small>({tipo})</small></span> '
        st.markdown(html_str, unsafe_allow_html=True)
        st.markdown("#### 📂 Árvore Sintática da Entidade (Estrutura Bruta):")

    # Exibe a saída de texto de forma legível e sem problemas de contraste
    st.code(st.session_state.resultados.get(chave_opcao, ""), language="text", wrap_lines=True)

    # 5. Gráfico exibido por último no final da página
    st.markdown("---")
    st.markdown("### 📊 Palavras Mais Frequentes no Texto")
    if st.session_state.tokens_grafico:
        contagem = Counter(st.session_state.tokens_grafico).most_common(10)
        palabras, frequencias = zip(*contagem)
        st.bar_chart(data=dict(zip(palabras, frequencias)), x_label="Palavras", y_label="Frequência")
    else:
        st.info("Estatísticas indisponíveis (o texto processado não contém palavras válidas suficientes).")
