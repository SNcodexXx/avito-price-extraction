import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='3'
import csv,json,re,math,sys,pickle
import numpy as np
from collections import Counter,defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier

H=r'[ \t\u00a0\u202f]'
NUM=rf'\d+(?:(?:{H}+|[.:,’\x27]{H}*)\d{{3}}(?!\d))*?(?:[,.]\d+)?'
# Prefer complete groups, while retaining alternate interpretations of ambiguous separators.
NUM=rf'\d+(?:(?:{H}+|[.:,’\x27]{H}*)\d{{3}}(?!\d))*(?:[,.]\d+)?'
DIG=re.compile(rf'(?<!\d){NUM}')
W=r'(?:од(?:ин|на|ну|ной|ного)|дв[аеух]|тр[иёе]х|три|четыр[ее]х|четыре|пят[ьи]|шест[ьи]|сем[ьи]|восем[ьи]|девят[ьи]|десят[ьи]|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|пят(?:ьдесят|десят)|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двест[и]|двестиписят|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|полтор[аы]|сот(?:ню|ку|очку)|полтинник|десятк[ау]|ты[сщ][ауиёе]?|тысяч[аиу]?|лям(?:а|ов|он)?|лимон(?:а|ов)?|мил[ьл]?ион(?:а|ов)?|полмиллиона|единичку|пят[её]рку|пару|пол)'
WORD=re.compile(rf'(?<![\w]){W}(?![\w])',re.I)
RUR=r'(?:руб(?:л(?:ей|я|ль|ём|е)?)?|р[эp]?|₽|€|\$|у\.? ?е\.?|доллар(?:ов|а)?|дирхам)'
SCALE=r'(?:т(?:ы(?:сяч[аиуе]?|сч?|щ[аи]?|ч|м)?|ич|сч|иш|ч|р|ок|ыр)?|тис(?:ич)?|тисяч|тысяч|м(?:лн?|ил(?:лион(?:а|ов)?|ион(?:а|ов)?)?|л\.н|иль)?|лям(?:а|ов)?|лимона?|[кk]{1,2}|сот|штук|лур|ҳазор)'
SFX=re.compile(rf'{H}*\.?{H}*(?:{SCALE}(?![а-яa-zё])(?:\.?{H}*{RUR}(?![а-яa-zё]))?|{RUR}(?![а-яa-zё])|[oо]{{3}}{H}+рублей)',re.I)
MONEY2=re.compile(rf'{H}+{NUM}(?:{SFX.pattern})?',re.I)
TAIL=re.compile(rf'(?:{H}*(?:/мес(?:яц)?|/час|/м2|/кг|[+]\s*(?:сч[её]тчики|коммуналка|ку))|{H}+(?:в (?:месяц|сутки)|за (?:квадрат|куб|человека)|с (?:ку|ндс)|нал|максимум|потолок|ежемесячный))(?![а-яa-zё])',re.I)
RANGE=re.compile(rf'{H}*(?:[-−–—/]|до|или){H}*(?=\d)',re.I)
MASK=re.compile(r'<[^<>\n]{1,95}>|\\u[0-9A-Fa-f]{4}|https?://\S+')
normnum=re.compile(rf'{NUM}')
NUMVAL=re.compile(r'\d+')
RE_WORDS=re.compile(r'[а-яa-zё]{2,}',re.I)
GREETING=re.compile(r'\b(?:здр\w*|добрый|доброе|добрая|доброй|доброго|вечер|утро|вечера|день|привет(?:ствую)?|добрыйдень|пожалуйста)\b',re.I)
PATTERNS = [
 r'\b(?:забер|забир|забра|куп|приобре|возьм|оформ|сним|снят|съем|аренд)\w*',
 r'\b(?:отда|прода|уступ|сдад|сда[её]|отпуст)\w*',
 r'\b(?:предло|предла|предлог)\w*',
 r'\b(?:бюджет|располага|рассчитыва|потолок|максим|лимит|предел|пределах|гранич)\w*',
 r'\b(?:готов|соглас|устро|подойд|подош|рассмотр|рассмат|устраива|интерес|вариант)\w*',
 r'\b(?:торг|договор|по рукам|сойтись|сойдем|сойд[её]м)\w*',
 r'\b(?:есть|имеется|на руках|в наличии|набер|наскреб|собер)\w*',
 r'\b(?:цена|цене|цену|сумма|стоим|сколько|поч[её]м)\w*',
 r'\b(?:ски|сниз|дешев|дорог|прибав|сбав|выч|сдела|доплат|накин)\w*',
 r'\b(?:достав|пересыл|транспор|курьер|комисс|почта|самовывоз)\w*',
 r'\b(?:обмен|бартер|взамен|меняю|доплат|рассроч|ипотек|залог|предопл|кредит|налог)\w*',
 r'\b(?:день|дня|дней|час|минут|номер|год|лет|мес|площ|кв|размер|цвет|вес|адрес|улиц|маршрут)\w*',
 r'\b(?:руб|тыс|тыщ|млн|миллион|денег|деньги|наличн)\w*|₽',
 r'\b(?:выше|ниже|больше|меньше|дороже|дешевле|только|всего)\b',
 r'\b(?:нет|увы|неа|отказ|без торга|не прода|не отд|не годит|откаж|спасибо|дорого|мало|дёшев)\w*',
 r'\b(?:да|хорошо|договорились|согласен|ок|давайте|устраивает)\b',
 r'\b(?:рын|озон|авито|другой|другие|новый|магазин|нашел|наш[её]л|видел|стоит|прода[её]тся|нашла|нашли|продал|купил|взял)\w*',
 r'\b(?:по|за|до|от|на|из|около|под|выше|ниже)\s*$',
 r'^[\s,.]*(?:это|этою|было|будет|стоит|торг|скидка|за|до|р\b|тыс\b)',
]
PATTERNS=list(map(lambda x:re.compile(x,re.I),PATTERNS))
VERTS=['Goods','Transport','Realty','Services']

def normalize(s):
    return re.sub(r'\s+',' ', re.sub(r'\d+(?:[.,]\d+)*',' # ', MASK.sub(' @ ',s.lower()))).strip()

def extract(raw):
    s=MASK.sub(lambda m:' '*len(m[0]),raw)
    items={}
    def add(a,b,h,kind):
        if b>a and raw[a:b].strip()==raw[a:b] and b-a<72:
            items.setdefault((a,b),(h,kind))
    def suffix(a,b,h,kind):
        add(a,b,h,kind)
        if raw[b:b+1]=='.': add(a,b+1,h,kind)
        su=SFX.match(s,b)
        ends=[b]
        if su:
            for m in re.finditer(r'[A-Za-zА-Яа-яЁё]+|[₽€$]',s[b:su.end()]):
                end=b+m.end()
                if end<su.end() and end>0 and s[end:end+1].isalpha():continue
                add(a,end,h,kind)
                ends.append(end)
                if s[end:end+1]=='.': add(a,end+1,h,kind)
                if end<su.end() and (s[b:end].strip(' .').lower() in ('млн','м','мил','тыс','тысяч','мл','лям','л','миллион')):
                    continue
            end=su.end()
            if s[b:end].strip(' .').lower() in ('млн','м','мил','тыс','тысяч','мл','лям','л','миллион'):
                more=MONEY2.match(s,end)
                if more: add(a,more.end(),h,kind+2)
        for end in (ends[0],ends[-1]):
            tail=TAIL.match(s,end)
            if tail: add(a,tail.end(),h,kind+2)
        return ends[-1]
    matches=list(DIG.finditer(s))
    for m in matches:
        a,b=m.span()
        # A spaced group of digits sometimes represents separate amounts.
        chunks=list(NUMVAL.finditer(m[0]))
        starts=[a]
        starts.extend(a+x.start() for x in chunks[1:] if m[0][x.start()-1] in ' \t\u00a0\u202f')
        for start in starts:
            end=suffix(start,b,a,0)
            for x in chunks[:-1]:
                sep=a+x.end()
                if sep>start and (s[sep].isspace() or (s[sep] in '.,:' and len(chunks)>2)):
                    suffix(start,sep,a,1)
        if len(chunks)==1 or len(chunks)==2:
            end=suffix(a,b,a,0)
        ran=RANGE.match(s,end)
        if ran:
            nxt=DIG.match(s,ran.end())
            if nxt:
                nend=nxt.end()
                add(a,nend,a,3)
                su=SFX.match(s,nend)
                if su: add(a,su.end(),a,3)
    for m in WORD.finditer(s):
        a,b=m.span()
        for i in range(5):
            end=suffix(a,b,a,5)
            if end>b and ('миллион' in s[a:b].lower() or 'тысяч' in s[a:end].lower()):
                b=end
            gap=re.match(rf'{H}+',s[b:])
            if not gap:break
            nx=WORD.match(s,b+gap.end())
            if not nx:
                if i==0 and re.match(r'мил|лям|тыс|лимон',s[a:b],re.I):
                    nx2=re.match(rf'(?:за{H}+)?{NUM}',s[b+gap.end():])
                    if nx2: suffix(a,b+gap.end()+nx2.end(),a,7)
                break
            b=nx.end()
    return sorted((a,b,h,k) for (a,b),(h,k) in items.items())

def value(p):
    p=p.lower()
    d=re.search(NUM,p)
    wm=WORD.match(p)
    typ=0
    if not d:
        if wm:
            typ=2 if re.match(r'мил|лям|лимон|миль|полмил',p) else 1 if re.match(r'тыс|тыщ|сотк|десятк|полтин',p) else 0
            return (1e6 if typ==2 else 1e3 if typ==1 else 0),typ,0
        return 0,0,0
    t=d[0]
    tc=re.sub(r'\s+','',t)
    if re.search(r'[.,]',tc):
        ts=re.split(r'[.,]',tc)
        if len(ts)>2 or len(ts[-1])==3:
            tc=''.join(ts)
        else:tc='.'.join(ts)
    try: base=float(tc)
    except ValueError: base=float(NUMVAL.search(tc)[0])
    sf=p[d.end():].strip(' .')
    if re.match(r'(?:м(?:л|ил|[. ])|лям|лимон|м\b|кк)',sf) or (wm and re.match(r'мил|лям|лимон',p)):
        typ=2
    elif re.match(r'(?:т|к\b|k\b)',sf):typ=1
    elif re.match(r'(?:р|₽|\$|€)',sf):typ=3
    amount=min(base,1e15)*(1000 if typ==1 else 1e6 if typ==2 else 1)
    return amount,typ,base

def to_log(x):
    return math.log10(abs(x)+1)

def feature_chat(messages,vert):
    # Leave buyer text intact for output. Normalized copies are used only for the models.
    originals=[m['text'] or '' for m in messages]
    sides=[bool(m['side']) for m in messages]
    normalized=[normalize(s) for s in originals]
    items=[extract(s) for s in originals]
    vals=[[value(raw[a:b]) for a,b,h,k in its] for raw,its in zip(originals,items)]
    buyer_c=[(j,a,b,h,k,v) for j,(its,vs) in enumerate(zip(items,vals)) if not sides[j] for (a,b,h,k),v in zip(its,vs)]
    buyers=[j for j,s in enumerate(sides) if not s]
    sellers=[j for j,s in enumerate(sides) if s]
    buyer_groups=sorted(set((j,h) for j,a,b,h,k,v in buyer_c))
    gindex={x:k for k,x in enumerate(buyer_groups)}
    cand_counts=Counter((j,h) for j,a,b,h,k,v in buyer_c)
    raw_counts=Counter(originals[j][a:b].lower() for j,a,b,h,k,v in buyer_c)
    numcounts=Counter((v[2],j,h) for j,a,b,h,k,v in buyer_c)
    distinct_count=Counter(v0 for v0,_,_ in numcounts)
    bygroup=defaultdict(list)
    for j,a,b,h,k,v in buyer_c:
        bygroup[j,h].append((a,b,k,v))
    focus=[]
    for j,raw in enumerate(originals):
        if sides[j]:continue
        if items[j]:
            focus.append(normalized[j][:400])
    combined=' | '.join(focus)[:1600]
    for j,a,b,h,k,(amount,typ,base) in buyer_c:
        raw=originals[j]
        p=raw[a:b]
        li,ri=raw[:a],raw[b:]
        la,ra=normalize(li),normalize(ri)
        li80,ri80=li[-100:],ri[:100]
        clause_l=re.split(r'[!?\n;]|\.(?!\d)',li)[-1][-160:]
        clause_r=re.split(r'[!?\n;]|(?<!\d)\.',ri)[0][:160]
        loc=normalize(clause_l)+' __price__ '+normalize(clause_r)
        p0=re.sub(r'\d','9',p.lower())
        p1=re.sub(r'\d+','9',p.lower())
        pm=re.search(NUM,p)
        sf=p[pm.end():].lower().strip() if pm else ''
        head=re.search(r'[а-яa-zё]+',p,re.I)
        # Summarize nearby turns, retaining offer, rejection, and counteroffer cues.
        ns0=[z for z in reversed(sellers) if z<j]
        ns1=[z for z in sellers if z>j]
        nb0=[z for z in reversed(buyers) if z<j]
        nb1=[z for z in buyers if z>j]
        ns0i=ns0[0] if ns0 else -1
        ns1i=ns1[0] if ns1 else -1
        nb0i=nb0[0] if nb0 else -1
        nb1i=nb1[0] if nb1 else -1
        sr0=normalized[ns0i][:240] if ns0 else ''
        sr1=normalized[ns1i][:240] if ns1 else ''
        by0=normalized[nb0i][:220] if nb0 else ''
        by1=normalized[nb1i][:220] if nb1 else ''
        sr1alt=normalized[ns1[1]][:180] if len(ns1)>1 and ns1[1]-j<6 else ''
        sr0alt=normalized[ns0[1]][:150] if len(ns0)>1 and j-ns0[1]<6 else ''
        after_ranges=bool(re.search(r'(?:-|−|–|—|/|\bдо|\bили)\s*$',li)) and bool(re.search(r'\d+[\s–—−\-/]*\s*$',li) or re.search(r'\d\s*(?:к|т|тыс\.?|млн)?\s+до\s*$',li,re.I))
        before_ranges=bool(RANGE.match(ri)) or bool(RANGE.match(raw[bygroup[j,h][-1][1]:]))
        g=bygroup[j,h]
        bigger=[v for aa,bb,kk,v in g if aa==a]
        neighbors=[v for z,aa,bb,hh,kk,v in buyer_c if (z,hh)!=(j,h)]
        stats=[
            VERTS.index(vert),len(originals),len(buyers),len(sellers),len(raw),len(la),len(ra),
            j,j/max(1,len(originals)-1),buyers.index(j),len(buyers)-buyers.index(j)-1,
            a,b,len(p),a/max(len(raw),1),b/max(len(raw),1),p.count(' '),p.count('.'),p.count(','),len(sf),
            sum(c.isdigit() for c in p),p[-1]=='.',p[-1].isdigit(),p[-1].isalpha(),p[-1] in '₽€$',
            p[0].isdigit(),p.isupper(),typ,k,to_log(amount),to_log(base),base%100==0,base%10==0,
            base%5==0,base%1==0,amount%1000==0, after_ranges,before_ranges,
            bool(li and li[-1].isalnum()),bool(ri and ri[0].isalnum()),
            bool(re.match(r'\s*[?]',ri)),bool(re.match(r'\s*[.,!;]',ri)),
            bool(re.match(r'\s*$',ri)), bool(re.match(r'^\s*$',li)),
            len(RE_WORDS.findall(la)),len(RE_WORDS.findall(ra)),
            len(RE_WORDS.findall(GREETING.sub('',la+' '+ra))),
            sum(x.isdigit() for x in li80),sum(x.isdigit() for x in ri80),
            len(buyer_c),len(buyer_groups),gindex[j,h],len(buyer_groups)-gindex[j,h]-1,
            len(items[j]),len({hh for aa,bb,hh,kk in items[j]}),cand_counts[j,h],raw_counts[p.lower()],distinct_count[base],
            b==max(bb for aa,bb,kk,v in g),a==min(aa for aa,bb,kk,v in g),sum(bb>b for aa,bb,kk,v in g if aa==a),
            to_log(max(v[0] for v in bigger))-to_log(amount),
            to_log(max((v[0] for v in neighbors),default=0))-to_log(amount),
            to_log(max((v[2] for v in neighbors),default=0))-to_log(base),
            sum(any(v[0]>amount and v[0]>0 for v in group) for key, group in ((key,[el[3] for el in gg]) for key,gg in bygroup.items()) if key!=(j,h)),
            ns0i>=0,ns1i>=0,j-ns0i if ns0 else -1,ns1i-j if ns1 else -1,len(sr0),len(sr1),len(by0),len(by1),
            ns0i==j-1,ns1i==j+1, '<VOICE>' in raw, 'подробности' in raw.lower(),
            len(RE_WORDS.findall(sr0)),len(RE_WORDS.findall(sr1))
        ]
        for other in (ns0i,ns1i,nb0i,nb1i):
            vv=vals[other] if other>=0 else []
            diff=[to_log(v[0])-to_log(amount) for v in vv]
            stats.extend((len(vv), min((abs(z) for z in diff),default=-1),min(diff,default=-99),max(diff,default=-99),
                          any(v[0]==amount and amount>0 for v in vv),any(v[2]==base and base>0 for v in vv),
                          to_log(max((v[2] for v in vv),default=0))-to_log(base)))
        for s in (la[-125:],ra[:125],sr0,sr1,by0,by1):
            stats.extend(bool(pat.search(s)) for pat in PATTERNS)
        suffix_near=normalize(ri[:24])
        leftword=RE_WORDS.findall(la[-50:])
        rightword=RE_WORDS.findall(ra[:50])
        noword=p if not pm else ''
        categories=[vert,p0,p1,sf,head[0].lower() if head else '',
                    leftword[-1] if leftword else '',rightword[0] if rightword else '',
                    la[-1:] or '_',ra[:1] or '_',
                    p[-1] if not p[-1].isdigit() else '#', str(int(base))[-2:] if base<1e15 else '_']
        sameword=(' __shape_'+normalize(p)+' ')
        text_local=la[-180:]+' __price__ '+ra[:180]
        text_shape=la[-100:]+sameword+ra[:115]
        text_reply=f' {sr0} __buyer__ {la[-100:]} __price__ {ra[:150]} __seller__ {sr1} '
        text_adj=f' {sr0} {sr0alt} __next__ {sr1} {sr1alt} __buyeradj__ {by0} __next__ {by1} '
        texts=[text_local,text_shape,text_reply,text_adj,combined,
               la[-26:]+' | '+p0+' | '+ra[:27],
               vert.lower()+' '+loc, f'{p0} | {la[-12:]} | {suffix_near}']
        yield (j,h,a,b,p),stats,categories,texts

def build():
    X=[]; D=[]; B=[]; L=[]; G=[]; M=[]; Y=[]; O=[]
    for split in ('train','val','test'):
        for row in csv.DictReader(open(split+'.csv',encoding='utf-8')):
            gs=len(M)
            vert=row['vertical']
            tar=row.get('target')
            M.append((split,row['chat_id'],vert,tar))
            msg=json.loads(row['payload'])
            for item,stats,cat,txt in feature_chat(msg,vert):
                j,h,a,b,p=item
                L.append(item); X.append(stats); D.append(cat); G.append(gs); B.append(txt)
                Y.append(tar==p)
            O.append(len(G))
    return np.array(X,np.float32),np.array(D),list(zip(*B)),np.array(G),M,np.array(Y,np.int8),L,np.array(O)

if __name__=='__main__' and sys.argv[1]=='build':
    data=build()
    with open('features.pkl','wb') as f:pickle.dump(data,f)
    X,D,B,G,M,Y,L,O=data
    seen=set(G[Y==1])
    for s in ('train','val','test'):
        print(s,len([m for m in M if m[0]==s]), sum(m[0]==s and i in seen for i,m in enumerate(M)),sum(m[0]==s and m[3] not in ('NONE',None) for m in M),flush=True)
    for i,m in enumerate(M):
        if m[0]=='val' and m[3]!='NONE' and i not in seen:print(m[2],repr(m[3]))
    print(X.shape,D.shape,len(B),flush=True)
