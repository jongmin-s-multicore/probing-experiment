import math
L={"train":["a060","a160","ind"],"interp":["a080","a125"],"extrap":["a026","a040","a200","a248"]}
A={"a026":0.259,"a040":0.399,"a060":0.599,"a080":0.801,"ind":1.0,"a125":1.249,"a160":1.6,"a200":2.0,"a248":2.479}
for s,ls in L.items():
    y=[math.log(A[l]) for l in ls]; mu=sum(y)/len(y)
    print(s,"mean-predictor MAE",sum(abs(v-mu) for v in y)/len(y))
