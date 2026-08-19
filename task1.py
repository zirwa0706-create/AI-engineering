import csv
import pandas as pd
cont=1
x=0
data=[]
while x<=70 and cont==1:
    s=list(input("enter your data separted by commas:").split(","))
    x+=1
    q=input("do you want to continue adding more data? if yes, press 1, else press 0: ")
    cont=int(q)
    data.append(s)

with open("data.csv","w",newline="",encoding="utf-8")as file:
    w=csv.writer(file)
    w.writerow(
        ["NAME","ROLL_NO","SUBJECT1","SUBJECT2"]
    )
    w.writerows(
        data)

df=pd.read_csv("data.csv")
df["total"]=df["SUBJECT1"]+df["SUBJECT2"]
df["percentage"]=df["total"]/200*100
print(df)