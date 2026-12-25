import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle


st.title("Passenger Survival Chance in the Titanic Journey")


pclass=st.slider('Enter the Passenger class for the user',1,3)

sex=st.selectbox('Enter the passeneger Gender',['male','female'])
sibsp=st.slider('Enter the passeneger total number os sibling and spouse',1,8)
parch=st.slider('Enter the passneger total number of parents and child',0,6)
Fare=st.number_input('Enter the Fare of the Passenger')
embarked=st.selectbox('Enter the passeneger station from where they started the journey ',['Southampton','Chebourg','Queenstown'])


data=pd.DataFrame([{'Pclass':pclass,'Sex':sex,'SibSp':sibsp,'Parch':parch,'Fare':Fare,'Embarked':embarked
}])
if st.button('Data'):
    st.write(data)
model=load_model('model.h5')

with open('label_encoder.pkl','rb') as file:
    label=pickle.load(file)

with open('OneHotEncoder.pkl','rb') as file:
    onehot=pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)      

data['Sex'] = label.transform(data['Sex'])

Embarked = onehot.transform(data[['Embarked']])

embarked = pd.DataFrame(
    Embarked,
    columns=onehot.get_feature_names_out(),
    index=data.index
)

data = pd.concat([data.drop(columns=['Embarked']), embarked], axis=1)

data[['Pclass','Sex', 'SibSp', 'Parch', 'Fare']] = scaler.transform(
    data[['Pclass','Sex' ,'SibSp', 'Parch', 'Fare']]
)
y=model.predict(data)

y=y[0][0]

def Chance(y):
    if y>0.5:
        return 'The passenger will survive the journey'
    else:
        return 'The passenger wont survive the journey'
    
    

if st.button('Predict Survival Chance'):
    st.write('Probability of passenger survival chance',y)
    st.write(Chance(y))
