"""Matrix factorization recommender (SGD)."""
import math, random

USERS=["Asha","Rohan","Meera","Kabir","Isha","Dev"]
ITEMS=["Space Epic","Cooking Show","Cricket Doc","AI Talks","Comedy Night","History Film","Dance Battle","Tech Review"]

def generate(seed=8):
    rng=random.Random(seed); k=3
    true_u=[[rng.gauss(0,0.8) for _ in range(k)] for _ in USERS]
    true_v=[[rng.gauss(0,0.8) for _ in range(k)] for _ in ITEMS]
    ratings=[]
    for u in range(len(USERS)):
        for i in range(len(ITEMS)):
            if rng.random()<0.75:
                r=3.4+sum(a*b for a,b in zip(true_u[u],true_v[i]))+rng.gauss(0,0.25)
                ratings.append((u,i,max(1.0,min(5.0,round(r,2)))))
    rng.shuffle(ratings); split=int(0.8*len(ratings))
    return ratings[:split],ratings[split:]

class MF:
    def __init__(self,n_users,n_items,k=4,seed=3):
        rng=random.Random(seed); self.k=k
        self.P=[[rng.gauss(0,0.1) for _ in range(k)] for _ in range(n_users)]
        self.Q=[[rng.gauss(0,0.1) for _ in range(k)] for _ in range(n_items)]
        self.bu=[0.0]*n_users; self.bi=[0.0]*n_items; self.mu=3.4
    def predict(self,u,i):
        return self.mu+self.bu[u]+self.bi[i]+sum(a*b for a,b in zip(self.P[u],self.Q[i]))
    def fit(self,train,test,epochs=120,lr=0.02,reg=0.02):
        for ep in range(epochs):
            random.Random(ep).shuffle(train)
            for u,i,r in train:
                err=r-self.predict(u,i)
                self.bu[u]+=lr*(err-reg*self.bu[u]); self.bi[i]+=lr*(err-reg*self.bi[i])
                for j in range(self.k):
                    pu,qi=self.P[u][j],self.Q[i][j]
                    self.P[u][j]+=lr*(err*qi-reg*pu); self.Q[i][j]+=lr*(err*pu-reg*qi)
            if ep%30==0 or ep==epochs-1:
                print(f" epoch {ep}: train RMSE={self.rmse(train):.3f} test RMSE={self.rmse(test):.3f}")
    def rmse(self,data):
        return math.sqrt(sum((r-self.predict(u,i))**2 for u,i,r in data)/len(data))
    def recommend(self,u,seen,n=3):
        cand=[(self.predict(u,i),ITEMS[i]) for i in range(len(ITEMS)) if i not in seen]
        return sorted(cand,reverse=True)[:n]

def main():
    print("=== ML Recommender Matrix Factorization Lab ===")
    train,test=generate()
    print(f"Ratings: {len(train)} train, {len(test)} test, sparsity shown by missing pairs")
    model=MF(len(USERS),len(ITEMS)); model.fit(train[:],test)
    baseline=math.sqrt(sum((r-3.4)**2 for _,_,r in test)/len(test))
    print("Test RMSE model:",round(model.rmse(test),3),"vs global-mean baseline:",round(baseline,3))
    seen={}
    for u,i,_ in train+test: seen.setdefault(u,set()).add(i)
    for u,name in enumerate(USERS[:4]):
        recs=model.recommend(u,seen.get(u,set()))
        print(f"{name}: top picks {[(t,round(s,2)) for s,t in recs]}")
    print("Latent factors capture taste dimensions no one labelled by hand.")
def user_similarity(model,u,v):
    a,b=model.P[u],model.P[v]
    num=sum(x*y for x,y in zip(a,b))
    den=math.sqrt(sum(x*x for x in a))*math.sqrt(sum(y*y for y in b))
    return num/den if den else 0.0

def extra_report():
    train,test=generate(); model=MF(len(USERS),len(ITEMS))
    model.fit(train[:],test,epochs=60)
    print("\n--- Extra: user similarity from latent factors ---")
    for u in range(len(USERS)):
        sims=sorted(((round(user_similarity(model,u,v),2),USERS[v]) for v in range(len(USERS)) if v!=u),reverse=True)
        print(f" {USERS[u]} most similar to {sims[0][1]} ({sims[0][0]})")


def worked_example():
    """One extra worked example plus design takeaways."""
    print("\n--- Worked example ---")
    try:
        result = len(generate()[0])
    except Exception as exc:  # demo safety net
        result = f"example unavailable: {exc}"
    print(" result:", result)
    takeaways = [
        "Biases capture generous users and popular items",
        "Regularisation prevents overfitting ratings",
        "Cold-start users need a fallback strategy",
    ]
    for i, note in enumerate(takeaways, 1):
        print(f" takeaway {i}: {note}")
    print("Extension idea: swap the seeded demo data for real input")
    print("while keeping the same core functions unchanged.")

if __name__=="__main__":
    main()
    extra_report()
    worked_example()

# Note: implicit-feedback variants (ALS) treat clicks and
# views as confidence-weighted preferences instead of star
# ratings, which suits streaming and shopping data.
# Explicit ratings are sparse in practice, so evaluation
# should also track ranking quality, not RMSE alone.
