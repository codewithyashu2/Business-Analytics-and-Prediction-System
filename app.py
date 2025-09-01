import os 
import io 
import tempfile
from datetime import datetime
from dateutil import parser
import numpy as np 
import pandas as pd
import streamlit as st
import plotly.express as px

#sckit learn 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# set the Environment Variable :-

os.environ["PATH"] += os.pathsep + r"D:\SPI\SPI Machine Learning\Project\ffmpeg\bin"

# Expectional imports : open Source
try :
    import whisper
except:
    whisper = None

try:
    from vosk import Model as VoskModel,KaldiRecognizer
    import wave
except:
    VoskModel = None
    KaldiRecognizer = None

from transformers import pipeline

#streamlit UI
st.set_page_config(page_title='Softpro Analytics',layout='wide')
st.title('Softpro Sales And Insights Dashboard')
st.caption('Audio -> Logs -> transcript -> Sentiment -> Insight -> Recommendation')

#side bars
st.sidebar.header('setting')
asr_engine = st.sidebar.selectbox("Select ASR engine",["whisper","vosk"])

if asr_engine == "whisper":
    whisper_size = st.sidebar.selectbox('Choose model size',['tiny','base','small','medium'],index=0)
else:
    vosk_model_dir = st.sidebar.text_input("vosk model directory",value="")


st.sidebar.markdown("---")
use_pretrained = st.sidebar.checkbox("Force Pretrained Sentiment (skip training even if labels exist)", value=False)

st.sidebar.markdown("---")
st.sidebar.write("**Export**")
save_intermediate = st.sidebar.checkbox('save precessed csv',value="")


#Utilities or Helpers : Custom


# wishper loading model
@st.cache_resource(show_spinner=False)
def load_whisper(model_size):
    if whisper is None:
        raise RuntimeError('wishper not installed,pip install open-api whisper or ffmpeg path error')
    return whisper.load_model(model_size)

# wishper vosk model
@st.cache_resource(show_spinner=False)
def load_vosk(model_dir):
    if not model_dir or not os.path.isdir(model_dir):
        raise RuntimeError('Valid VOSK Model directory not found')
    if VoskModel is None:
        raise RuntimeError('Vsok not installed Please use pip install vosk')
    return VoskModel(model_dir)

# High Frequency pipelines to be loaded
# open source distilbert-base-uncased-finetuned-sst-2-english
# https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
# sentiment Analysis best model
@st.cache_resource(show_spinner=False)
def load_hf_pipeline():
    return pipeline('sentiment-analysis',model='distilbert-base-uncased-finetuned-sst-2-english')


# training of model : test_split_technique
@st.cache_resource(show_spinner=False)
def train_sklearn_sentiment(texts: pd.Series, labels :pd.Series):
    # Most + ve ,Most -ve and Most Average Nuetral
    y = labels.astype(str).str.lower().replace({
        "pos" : "positive",
        "neg" : "negative",
        "neu" : "neutral",
        "n" : "negative",
        "p" :"positive"
    })

    X_train,X_test, y_train,y_test = train_test_split(texts,y,test_size=0.2,random_state=42,stratify=y)
    #vectorization Technique

    vectorizer = TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=50000)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    # Logistic Regression
    clf = LogisticRegression(max_iter=200)
    clf.fit(Xtr,y_train)

    #prediciton label
    y_pred = clf.predict(Xte)
    #report
    report = classification_report(y_test,y_pred,output_dict=False)
    return vectorizer,clf,report

# date handling
def safe_parse_date(x):
    if pd.isna(x):
        return None
   
    try:
        return parser.parse(str(x),dayfirst=False,yearfirst=True)
    except Exception:
        return None
   

# Application Logic : Transcribe logic
def transcribe_with_whisper(audio_bytes:bytes,model,filename:str):
    with tempfile.NamedTemporaryFile(delete=False,suffix=os.path.splitext(filename)[1] or ".wav"or ".mp3") as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        path = tmp.name
   
    try:
        result = model.transcribe(path)
        return result.get("text","").strip()
    finally:
        try:
            os.remove(path)
        except Exception:
            print('Exception while Transcribing')


# transcribe logic for vosk
def transcribe_with_vosk(audio_bytes:bytes,model,filename:str):
    with tempfile.NamedTemporaryFile(delete=False,suffix=os.path.splitext(filename)[1] or ".wav" or ".mp3") as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        path = tmp.name

    try:
        if not path.lower().endswith(".wav"):
            return "[vosk] please upload wav (16k) mono audio file"
        if not path.lower().endswith(".mp3"):
            return "[vosk] please upload mp3 (16k) mono audio file"
        wf = wave.open(path,"wb")

        if wf.getnchannels()!=1 or wf.getsampwidth()!=2:
            return "[vosk] wav or mp3 must be 16-bit frame audio, convert your file or use whisper"
       
        rec = KaldiRecognizer(model,wf.getframerate())
        rec.SetWords(True)
        text_pieces = []
        while True:
            data = wf.readframes(4000)
            if len(data) ==0:
                break
            if rec.AcceptWaveform(data):
                res = rec.Result()
                text_pieces.append(res)
        final = rec.FinalResult()
        text_pieces.append(final)

        #Text Pieces will be joins
        return "".join(text_pieces)
    except Exception as e:
        return f"[VOSK Error] {e}"
    finally:
        try:
            os.remove(path)
        except Exception:
            print('VOSK Path Removal Error')

#------------Ui Part -----------
st.subheader('step 1 : Upload Data')
col1,col2 = st.columns([1,1])

with col1:
    csv_file = st.file_uploader('upload the csv logs(remarks,student,year,tech stack,location,date optional label)',type=['csv'])

with col2:
    audio_files = st.file_uploader('Uplaod All Call logs (.mp3/wav)',type=['mp3','wav','mp4a'],accept_multiple_files=True)

# ========= Data Framing and Column Mapping =============================
if csv_file is not None:
    try:
        df_raw  = pd.read_csv(csv_file) #Encoding : utf-8 Universal
    except Exception:
        df_raw = pd.read_csv(csv_file,encoding='latin-1') #latin Encoding
        st.success(f'CSV loaded with shape {df_raw.shape}')
   
    with st.expander("Map the columsn"):
        cols = ["<None>"] + list(df_raw.columns)
        map_student = st.selectbox('student name column:',cols=cols.index('student_name') if 'student_name' in df_raw.columns else 0)
        map_year = st.selectbox('student year column:',cols=cols.index('student_year') if 'student_year' in df_raw.columns else 0)
        map_tech = st.selectbox('student tech column:',cols=cols.index('student_tech') if 'student_tech' in df_raw.columns else 0)
        map_loc = st.selectbox('student location column:',cols=cols.index('student_loc') if 'student_loc' in df_raw.columns else 0)
        map_remarks = st.selectbox('student Remarks/comment:',cols=cols.index('student_remarks') if 'student_remarks' in df_raw.columns else 0)
        map_callid = st.selectbox('call ID column:',cols=cols.index('student_callid') if 'student_callid' in df_raw.columns else 0)
        map_date = st.selectbox('student date column:',cols=cols.index('student_date') if 'student_date' in df_raw.columns else 0)
        map_label = st.selectbox('student sentiment label:',cols=cols.index('student_label') if 'student_label' in df_raw.columns else 0)
   
    def pick(colname):
        return None if colname == "<None>" else df_raw[colname]
   
    #Dataframe Networking or data-linking as per the model training
    df = pd.DataFrame({
        'student_callid': pick(map_callid) if map_callid !="<None>" else pd.Series([None])*len(df_raw),
        'student_name': pick(map_student) if map_student !="<None>" else pd.Series([None])*len(df_raw),
        'student_year': pick(map_year) if map_year !="<None>" else pd.Series([None])*len(df_raw),
        'student_tech': pick(map_tech) if map_tech !="<None>" else pd.Series([None])*len(df_raw),
        'student_loc': pick(map_loc) if map_loc !="<None>" else pd.Series([None])*len(df_raw),
        'student_remarks': pick(map_remarks) if map_remarks !="<None>" else pd.Series([None])*len(df_raw),
        'student_date': pick(map_date) if map_date !="<None>" else pd.Series([None])*len(df_raw),
        'student_label': pick(map_label) if map_label !="<None>" else pd.Series([None])*len(df_raw)
    })
   
    if "date" in df.columns:
        df['date_parsed'] = df['date'].apply(safe_parse_date)
    else:
        df['date_parsed'] = None
else:
    df = None

# ================= Transcribe Process ===================================

# mp3 files (audio files) -> text  data
transcripts = []

if audio_files :
    st.subheader("Step 2: : Transcribe Audio")
    #Handling the transcribe process as per the model selection
    if asr_engine == "whisper":
        try:
            whisper_model = load_whisper(whisper_size)
        except Exception as e:
            st.error(f'whisper model loading error {str(e)}')
    else:
        #vosk model 
        try:
            vosk_model = load_vosk(vosk_model_dir)
        except Exception as e:
            st.error(f'vosk model error {str(e)}')
            vosk_model = None
            
#step for the first time model will be download and strored in the 
#cache memory . till that time your screen will be freezed or not .
#so there should be some mechanism to load the progress or No.
#Progress bar must be used to share the progresss how much model is loaded
#0% -> 20% -> 30% -> ------> 100%

    prog = st.progress(0)
    for i,f in enumerate(audio_files): #generator function.
        audio_bytes = f.read()
        if asr_engine == "whisper" and 'whisper_model' in locals() and whisper_model is not None:
            text = transcribe_with_whisper(audio_bytes,whisper_model,f.name)
        elif asr_engine == "vosk" and 'vosk_model' in locals() and vosk_model is not None:
            text = transcribe_with_vosk(audio_bytes,vosk_model,f.name)  
        else :
            text = '[Asr not available]'
        transcripts.append({
            'call_id' : os.path.splitext(os.path.basename(f.name))[0],
            'transcript_text' : text
        })
        prog.progress(int(((+1)/len(audio_files))*100))
#make new data frame using transcribe progress.
if transcripts:
    df_tr = pd.DataFrame(transcripts)
else:
    df_tr = pd.DataFrame(columns=['call_id','transcripts_text'])

#merge the transcribe process with csv : data set audio and text files 
#final data set with merging call logs and data set.

if df is not None:
    st.subheader('step 3 Merge Logs + Transcripts')

    if df['call_id'].notna().any() and not df_tr.empty:
        merged = pd.merge(df.df_tr,on = 'call_id',how = 'outer')
    else:
        merged = df.copy()
        if not df_tr.empty:
            extra = pd.DataFrame({
                "call_id":df_tr['call_id'],
                "student_name":None,
                "year":None,
                "location":None,
                "remarks":"",
                "data":None,
                "label":None,
                "data_parsed":None,
                "transcript_text":df_tr['transcript_text']
            })
            merged = pd.concat([merged,extra],ignore_index=True)
    merged['remark'] = merged['remark'].fillna("")
    merged['transcript_text'] = merged['transcript_text'].fillna("")
    merged['combined_text'] = (merged['remark'].astype(str)+" " + merged['transcript_text'].astype(str).astype(str)).str.strip()
    st.dataframe(merged.head(50),use_container_width=True)
else:
    merged = None

# ML Pipeline and skit Learn 
#model Training and Sentiment Analysis
if merged is not None and len(merged)>0:
    st.subheader("Step 4: Sentiment Analysis")
    can_train = ("label" in merged.columns) and merged['label'].notna().any() and not use_pretrained
    
    if can_train:
        st.write('Traning Steps TF-IDF + Logistic Regression')
        with st.spinner('Traninig Model.....Please wait'):
            try:
                vectorizer,clf,report = train_sklearn_sentiment(merged['combined_text']).fillna("").merged['label']
                st.text("Classification Report using hold out test \n"+report)
                #x data : train
                #y data : test
                Xall = vectorizer.transform(merged["combined_text"].fillna(""))
                merged['sentiment'] = clf.predict(Xall)
                merged['sentiment_score'] = np.nan
                model_used  = 'custom_sklearn'
                #prediction Algorithms
            except Exception as e:
                st.error(f'Training Failed :{e} using pretrained model pipeline')
                can_train = False
    if not can_train:
        with st.spinner('Running pre-trained sentiment model'):
            nlp = load_hf_pipeline()
            preds =[]
            scores = []
            for txt in merged["combined_text"].fillna(""):
                try:
                    # 1024,2048,4096
                    r = nlp(txt[:4096])[0]
                    label = r['label'].lower()
                    if label == 'positive':
                        preds.append('poastive')
                    elif label == 'negative':
                        preds.append('negative')
                    else: 
                        preds.append(label)
                    scores.append(float(r.get('score',np.nan)))
                except Exception as e :
                    print(f'Exception in cannot train {str(e)}')
                    preds.append('neutral')
                    scores.append(np.nan)
            merged['sentiment'] = preds
            merged['sentiment_scores'] = scores
            model_used = 'hf_distilbert'
    st.sucess(f'sentiment computed using {model_used}')

    #-----------------------------
    ## Analytics
    #-----------------------------

    #location.tech_steck 
    st.subheader('5) Analytics')
    colA,colB,colC = st.columns(3)

    with colA : #distribution of the pie chart 
        fig = px.pie(merged, names='sentiment',title='sentiment distribution')
        st.plotly_chart(fig,use_container_width=True)

    #location Analysis
    with colB:
        if 'location' in merged.columns:
            fig2 = px.ber(merged.fillna({'location','unknown'}),
            x='location',color='sentiment',title='sentiment by location')
            st.plotly_chart(fig2,use_container_width=True)

    with colC:
        if 'location' in merged.columns:
            fig3 = px.bar(merged.fillna({'tech_stack','unknown'}),
            x='tech_stack',color='sentiment',title='sentiment by tech stack')
            st.plotly_chart(fig3,use_container_width=True)
    #Trends Analytics

    if 'data_parsed' in merged.columns and merged['data_parsed'].notna().any():
        temp = merged.copy()
        temp['month'] = temp['date_parsed'].dt.to_period('M').astype('str')    
        ts = temp.groupby(['month','sentiment']).size().reset_index(name='count')
        fig4 = px.lines(ts,x='month',y='count',color='sentiment',markers=True,title='Monthly Sentiment Trend')
        st.plotly_chart(fig4,use_container_width=True)

    #Negative Keywords
    st.markdown('### Top Negative Keywords')
    neg = merged[merged['sentiment']=='negative']['combined_text'].dropna()
    if len(neg)>=3:
        vec = TfidfVectorizer(max_features=50,stop_words='english')
        x = vec.fit_transform(neg)
        #summations
        vec = np.asarray(x.sum(axis=0)).ravel() 
        sums = np.asarray(x.sum(axis=0)).ravel()
        #vocabulary
        vocab = np.array(vec.get_features_names_out())
        kw_df = pd.DataFrame({"keyword":vocab,"scores":sums}).sort_value("scores",ascending=False).head(20)
        pd.DataFrame({
            'keyword' : vocab,
            'score' : sums
        }).sort_values('scores',ascending=False).head(20)
        fig5 = px.bar(kw_df,y='scores',title='Top Negative Keyword(TF-IDF Vector)')
        st.plotly_chart(fig5,use_container_width=True) 
    else:
        st.info('Not Enough Negative Smaple to extract Keywords')    

    #Recommendation 

    def gen_recos(df_:pd.DataFrame):
        recos =[]
        #overall negativity
        total = len(df_)
        negc = (df['sentiment']=='negative').sum()
        if total>0 and negc/total > 0.4:
            pass

    st.subheader('step 7:Top Recommendation ')
    #process csv
    st.subheader('step 7 : Download the CSV or Export')
    if save_intermediate:
        out_csv = merged.copy()
        out_buf = io.StringIO()
        out_csv.to_csv(out_csv,index=False)
        fname = f'softpro_processed_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        st.download('Download the CSV ',data=out_buf.getvalue(),file_name=fname,mine='text/csv')
else:
    st.info('Upload at least a csv or audio file to process')