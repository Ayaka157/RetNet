import numpy as np, glob, os
def toks(f):
    a=np.load(f,mmap_mode="r"); return int(np.prod(a.shape))
main={}
for f in sorted(glob.glob("data_cache/pretrain_v2/*.npy")):
    n=os.path.basename(f)
    if "val" in n: continue
    grp=n.rsplit("_",1)[0] if n[-9:-4].isdigit() else n[:-4]
    main.setdefault(grp,0); main[grp]+=toks(f)
print("train groups:",{k:round(v/1e9,4) for k,v in main.items()})
main_total=sum(main.values())-main["skypile"]
en=main["fineweb_edu"]+main["cosmopedia"]+main["open_web_math"]
zh=main["chinese_fineweb_edu_v2"]+main["wikipedia_zh"]+main["poetry_zh"]
print("non-sky",main_total,"zh",zh,"en",en,"zh_share",zh/main_total)
# anneal mix: 25 zh shards + fineweb 0000-0001 + cosmo 0000-0001 + math 0000
an=zh
for pat in ["fineweb_edu_0000[01].npy","cosmopedia_0000[01].npy","open_web_math_00000.npy"]:
    for f in glob.glob("data_cache/pretrain_v2/"+pat): an+=toks(f)
an_en=an-zh
print("anneal total",an,"en",an_en,"zh_share",zh/an)
A=14000*65536; B=44000*65536; C=22000*65536; D=6000*65536
print("A",A,"B",B,"C",C,"D",D,"sum",A+B+C+D)
zh_ab=(A+B)*zh/main_total; en_ab=(A+B)*en/main_total
zh_c=C*zh/an; en_c=C*an_en/an
print("zh_ab",round(zh_ab/1e9,4),"en_ab",round(en_ab/1e9,4),"zh_c",round(zh_c/1e9,4),"en_c",round(en_c/1e9,4))
print("zh_total",round((zh_ab+zh_c)/1e9,4),"en_total",round((en_ab+en_c)/1e9,4))
print("zh passes",round((zh_ab+zh_c)/zh,4),"en passes",round((en_ab+en_c)/en,4))
for name,tot in (("fineweb_edu",main["fineweb_edu"]),("cosmopedia",main["cosmopedia"]),("open_web_math",main["open_web_math"])):
    ab=(A+B)*tot/main_total; c=C*(toks({"fineweb_edu":"data_cache/pretrain_v2/fineweb_edu_00000.npy","cosmopedia":"data_cache/pretrain_v2/cosmopedia_00000.npy","open_web_math":"data_cache/pretrain_v2/open_web_math_00000.npy"}[name])+
         (toks("data_cache/pretrain_v2/"+name+"_00001.npy") if name!="open_web_math" else 0))/an
    print(name,"A+B",round(ab/1e6,1),"M  C",round(c/1e6,1),"M  total",round((ab+c)/1e6,1),"M  passes",round((ab+c)/tot,3))
