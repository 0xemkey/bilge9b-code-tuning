#!/usr/bin/env python3
"""
Builds and self-verifies a deterministic 30-task Turkish-docstring Python coding
benchmark (data/tr_python_eval.jsonl) to measure Turkish-to-Python code generation
alongside HumanEval and MBPP. Every task's canonical solution is executed against
its own unit tests before saving.
"""

import hashlib
import json
from pathlib import Path

TASKS = [
    {
        "task_id": "TRPy/0",
        "entry_point": "cift_toplam",
        "prompt": 'def cift_toplam(sayilar: list[int]) -> int:\n    """Verilen tam sayi listesindeki tum cift sayilarin toplamini dondur."""\n',
        "canonical_solution": "    return sum(x for x in sayilar if x % 2 == 0)\n",
        "test": "assert cift_toplam([1, 2, 3, 4, 5, 6]) == 12\nassert cift_toplam([1, 3, 5]) == 0\nassert cift_toplam([]) == 0\nassert cift_toplam([-2, -4, 3]) == -6\n",
    },
    {
        "task_id": "TRPy/1",
        "entry_point": "palindrom_mu",
        "prompt": 'def palindrom_mu(metin: str) -> bool:\n    """Bosluklari ve buyuk-kucuk harf farkini yoksayarak metnin palindrom olup olmadigini dondur."""\n',
        "canonical_solution": '    temiz = "".join(c.lower() for c in metin if not c.isspace())\n    return temiz == temiz[::-1]\n',
        "test": 'assert palindrom_mu("ey edip adanada pide ye") is True\nassert palindrom_mu("Kabak") is True\nassert palindrom_mu("merhaba") is False\nassert palindrom_mu("") is True\n',
    },
    {
        "task_id": "TRPy/2",
        "entry_point": "fibonacci",
        "prompt": 'def fibonacci(n: int) -> int:\n    """0-indeksli n-inci Fibonacci sayisini dondur (fibonacci(0)=0, fibonacci(1)=1)."""\n',
        "canonical_solution": "    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "test": "assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(2) == 1\nassert fibonacci(10) == 55\nassert fibonacci(15) == 610\n",
    },
    {
        "task_id": "TRPy/3",
        "entry_point": "asal_mi",
        "prompt": 'def asal_mi(n: int) -> bool:\n    """Verilen n tam sayisinin asal sayi olup olmadigini dondur."""\n',
        "canonical_solution": "    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n",
        "test": "assert asal_mi(1) is False\nassert asal_mi(2) is True\nassert asal_mi(17) is True\nassert asal_mi(18) is False\nassert asal_mi(97) is True\nassert asal_mi(-5) is False\n",
    },
    {
        "task_id": "TRPy/4",
        "entry_point": "kelime_sayisi",
        "prompt": 'def kelime_sayisi(metin: str) -> dict[str, int]:\n    """Metindeki her kelimenin kucuk harfe cevrilmis halinin kac kez gectigini sozluk olarak dondur."""\n',
        "canonical_solution": "    sonuc = {}\n    for k in metin.lower().split():\n        sonuc[k] = sonuc.get(k, 0) + 1\n    return sonuc\n",
        "test": 'assert kelime_sayisi("Ali veli ali") == {"ali": 2, "veli": 1}\nassert kelime_sayisi("") == {}\nassert kelime_sayisi("a A b") == {"a": 2, "b": 1}\n',
    },
    {
        "task_id": "TRPy/5",
        "entry_point": "ikinci_en_buyuk",
        "prompt": 'def ikinci_en_buyuk(sayilar: list[int]) -> int | None:\n    """Listedeki birbirinden farkli elemanlar arasindan ikinci en buyuk sayiyi dondur; yoksa None dondur."""\n',
        "canonical_solution": "    benzersiz = sorted(set(sayilar), reverse=True)\n    return benzersiz[1] if len(benzersiz) >= 2 else None\n",
        "test": "assert ikinci_en_buyuk([10, 20, 20, 5]) == 10\nassert ikinci_en_buyuk([7, 7, 7]) is None\nassert ikinci_en_buyuk([]) is None\nassert ikinci_en_buyuk([-1, -5, -2]) == -2\n",
    },
    {
        "task_id": "TRPy/6",
        "entry_point": "duzlestir",
        "prompt": 'def duzlestir(matris: list[list[int]]) -> list[int]:\n    """Iki boyutlu listeyi tek boyutlu duz bir listeye cevir."""\n',
        "canonical_solution": "    return [x for satir in matris for x in satir]\n",
        "test": "assert duzlestir([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]\nassert duzlestir([[], [1]]) == [1]\nassert duzlestir([]) == []\n",
    },
    {
        "task_id": "TRPy/7",
        "entry_point": "anagram_mi",
        "prompt": 'def anagram_mi(a: str, b: str) -> bool:\n    """Bosluklari ve buyuk-kucuk harf farkini yoksayarak iki metnin anagram olup olmadigini dondur."""\n',
        "canonical_solution": '    s1 = sorted(c.lower() for c in a if not c.isspace())\n    s2 = sorted(c.lower() for c in b if not c.isspace())\n    return s1 == s2\n',
        "test": 'assert anagram_mi("Listen", "Silent") is True\nassert anagram_mi("a gentleman", "elegant man") is True\nassert anagram_mi("elma", "armut") is False\n',
    },
    {
        "task_id": "TRPy/8",
        "entry_point": "tekrarlari_kaldir",
        "prompt": 'def tekrarlari_kaldir(liste: list) -> list:\n    """Elemanlarin ilk gorundugu sirayi koruyarak tekrarlanan elemanlari kaldir."""\n',
        "canonical_solution": "    gorulen = set()\n    sonuc = []\n    for x in liste:\n        if x not in gorulen:\n            gorulen.add(x)\n            sonuc.append(x)\n    return sonuc\n",
        "test": "assert tekrarlari_kaldir([3, 1, 2, 3, 2, 4]) == [3, 1, 2, 4]\nassert tekrarlari_kaldir([]) == []\nassert tekrarlari_kaldir(['a', 'b', 'a']) == ['a', 'b']\n",
    },
    {
        "task_id": "TRPy/9",
        "entry_point": "faktoriyel",
        "prompt": 'def faktoriyel(n: int) -> int:\n    """Negatif olmayan n tam sayisinin faktoriyelini hesapla (0! = 1)."""\n',
        "canonical_solution": "    sonuc = 1\n    for i in range(2, n + 1):\n        sonuc *= i\n    return sonuc\n",
        "test": "assert faktoriyel(0) == 1\nassert faktoriyel(1) == 1\nassert faktoriyel(5) == 120\nassert faktoriyel(7) == 5040\n",
    },
    {
        "task_id": "TRPy/10",
        "entry_point": "ebob",
        "prompt": 'def ebob(a: int, b: int) -> int:\n    """Iki pozitif tam sayinin en buyuk ortak bolenini (EBOB) dondur."""\n',
        "canonical_solution": "    while b:\n        a, b = b, a % b\n    return abs(a)\n",
        "test": "assert ebob(48, 18) == 6\nassert ebob(17, 13) == 1\nassert ebob(100, 25) == 25\n",
    },
    {
        "task_id": "TRPy/11",
        "entry_point": "parantez_dengeli_mi",
        "prompt": 'def parantez_dengeli_mi(metin: str) -> bool:\n    """Metindeki (), [], {} parantezlerinin dogru ve dengeli kapanip kapanmadigini dondur."""\n',
        "canonical_solution": '    eslesme = {")": "(", "]": "[", "}": "{"}\n    yigin = []\n    for c in metin:\n        if c in "([{":\n            yigin.append(c)\n        elif c in eslesme:\n            if not yigin or yigin.pop() != eslesme[c]:\n                return False\n    return len(yigin) == 0\n',
        "test": 'assert parantez_dengeli_mi("([{}])") is True\nassert parantez_dengeli_mi("(]") is False\nassert parantez_dengeli_mi("a + (b * [c - d])") is True\nassert parantez_dengeli_mi("(((") is False\n',
    },
    {
        "task_id": "TRPy/12",
        "entry_point": "ikili_arama",
        "prompt": 'def ikili_arama(sirali_liste: list[int], hedef: int) -> int:\n    """Artan sirali listede hedef elemanin indeksini dondur; bulunamazsa -1 dondur."""\n',
        "canonical_solution": "    sol, sag = 0, len(sirali_liste) - 1\n    while sol <= sag:\n        orta = (sol + sag) // 2\n        if sirali_liste[orta] == hedef:\n            return orta\n        elif sirali_liste[orta] < hedef:\n            sol = orta + 1\n        else:\n            sag = orta - 1\n    return -1\n",
        "test": "assert ikili_arama([1, 3, 5, 7, 9], 7) == 3\nassert ikili_arama([1, 3, 5, 7, 9], 2) == -1\nassert ikili_arama([], 1) == -1\nassert ikili_arama([42], 42) == 0\n",
    },
    {
        "task_id": "TRPy/13",
        "entry_point": "transpoz",
        "prompt": 'def transpoz(matris: list[list[int]]) -> list[list[int]]:\n    """Dikdortgen bir matrisin transpozunu (satir ve sutunlarin yer degistirmis halini) dondur."""\n',
        "canonical_solution": "    if not matris:\n        return []\n    return [list(sutun) for sutun in zip(*matris)]\n",
        "test": "assert transpoz([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpoz([[1]]) == [[1]]\nassert transpoz([]) == []\n",
    },
    {
        "task_id": "TRPy/14",
        "entry_point": "unlu_say",
        "prompt": 'def unlu_say(metin: str) -> int:\n    """Metindeki Turkce ve Ingilizce sesli harflerin (a, e, i, o, u, \u0131, \u00f6, \u00fc) toplam sayisini dondur."""\n',
        "canonical_solution": '    unluler = set("aeiou\u0131\u00f6\u00fcAEIOU\u0130\u00d6\u00dcI")\n    return sum(1 for c in metin if c in unluler)\n',
        "test": 'assert unlu_say("merhaba") == 3\nassert unlu_say("T\u00fcrkiye") == 3\nassert unlu_say("xyz") == 0\n',
    },
    {
        "task_id": "TRPy/15",
        "entry_point": "basamak_toplami",
        "prompt": 'def basamak_toplami(n: int) -> int:\n    """Verilen tam sayinin (negatifse mutlak degerinin) rakamlarinin toplamini dondur."""\n',
        "canonical_solution": "    return sum(int(c) for c in str(abs(n)))\n",
        "test": "assert basamak_toplami(1234) == 10\nassert basamak_toplami(-905) == 14\nassert basamak_toplami(0) == 0\n",
    },
    {
        "task_id": "TRPy/16",
        "entry_point": "iki_toplam",
        "prompt": 'def iki_toplam(sayilar: list[int], hedef: int) -> tuple[int, int] | None:\n    """Toplami hedefe esit olan iki farkli elemanin (i, j) indeks ciftini (i < j) dondur; yoksa None."""\n',
        "canonical_solution": "    gorulen = {}\n    for idx, val in enumerate(sayilar):\n        fark = hedef - val\n        if fark in gorulen:\n            return (gorulen[fark], idx)\n        gorulen[val] = idx\n    return None\n",
        "test": "assert iki_toplam([2, 7, 11, 15], 9) == (0, 1)\nassert iki_toplam([3, 2, 4], 6) == (1, 2)\nassert iki_toplam([1, 2, 3], 10) is None\n",
    },
    {
        "task_id": "TRPy/17",
        "entry_point": "sirali_birlestir",
        "prompt": 'def sirali_birlestir(a: list[int], b: list[int]) -> list[int]:\n    """Artan sirali iki tam sayi listesini tek bir artan sirali liste olarak birlestir."""\n',
        "canonical_solution": "    i = j = 0\n    sonuc = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            sonuc.append(a[i]); i += 1\n        else:\n            sonuc.append(b[j]); j += 1\n    sonuc.extend(a[i:])\n    sonuc.extend(b[j:])\n    return sonuc\n",
        "test": "assert sirali_birlestir([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]\nassert sirali_birlestir([], [1, 2]) == [1, 2]\nassert sirali_birlestir([1, 1], [1]) == [1, 1, 1]\n",
    },
    {
        "task_id": "TRPy/18",
        "entry_point": "en_uzun_kelime",
        "prompt": 'def en_uzun_kelime(cumle: str) -> str:\n    """Cumledeki en uzun kelimeyi dondur; esitlik halinde ilk geceni dondur. Bos cumlede bos string dondur."""\n',
        "canonical_solution": '    kelimeler = cumle.split()\n    return max(kelimeler, key=len) if kelimeler else ""\n',
        "test": 'assert en_uzun_kelime("kedi kopek kus") == "kopek"\nassert en_uzun_kelime("bir iki uc") == "bir"\nassert en_uzun_kelime("") == ""\n',
    },
    {
        "task_id": "TRPy/19",
        "entry_point": "kaydir",
        "prompt": 'def kaydir(liste: list, k: int) -> list:\n    """Listeyi saga dogru k adim dairesel olarak kaydirip yeni bir liste dondur."""\n',
        "canonical_solution": "    if not liste:\n        return []\n    k = k % len(liste)\n    return liste[-k:] + liste[:-k] if k else list(liste)\n",
        "test": "assert kaydir([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]\nassert kaydir([1, 2, 3], 3) == [1, 2, 3]\nassert kaydir([], 5) == []\n",
    },
    {
        "task_id": "TRPy/20",
        "entry_point": "rle_sikistir",
        "prompt": 'def rle_sikistir(metin: str) -> str:\n    """Ardisik ayni karakterleri karakter+sayi seklinde Run-Length Encoding ile sikistir (orn: aaabb -> a3b2)."""\n',
        "canonical_solution": '    if not metin:\n        return ""\n    parcalar = []\n    mevcut = metin[0]\n    sayac = 1\n    for c in metin[1:]:\n        if c == mevcut:\n            sayac += 1\n        else:\n            parcalar.append(f"{mevcut}{sayac}")\n            mevcut = c\n            sayac = 1\n    parcalar.append(f"{mevcut}{sayac}")\n    return "".join(parcalar)\n',
        "test": 'assert rle_sikistir("aaabbc") == "a3b2c1"\nassert rle_sikistir("a") == "a1"\nassert rle_sikistir("") == ""\n',
    },
    {
        "task_id": "TRPy/21",
        "entry_point": "medyan",
        "prompt": 'def medyan(sayilar: list[float]) -> float:\n    """Bos olmayan sayi listesinin medyanini (ortanca degerini) float olarak dondur."""\n',
        "canonical_solution": "    s = sorted(sayilar)\n    n = len(s)\n    orta = n // 2\n    if n % 2 == 1:\n        return float(s[orta])\n    return (s[orta - 1] + s[orta]) / 2.0\n",
        "test": "assert medyan([3, 1, 2]) == 2.0\nassert medyan([1, 2, 3, 4]) == 2.5\nassert medyan([10]) == 10.0\n",
    },
    {
        "task_id": "TRPy/22",
        "entry_point": "asal_carpanlar",
        "prompt": 'def asal_carpanlar(n: int) -> list[int]:\n    """1\'den buyuk n tam sayisinin asal carpanlarini kucukten buyuge (tekrarli olarak) dondur."""\n',
        "canonical_solution": "    carpanlar = []\n    d = 2\n    while d * d <= n:\n        while n % d == 0:\n            carpanlar.append(d)\n            n //= d\n        d += 1\n    if n > 1:\n        carpanlar.append(n)\n    return carpanlar\n",
        "test": "assert asal_carpanlar(12) == [2, 2, 3]\nassert asal_carpanlar(13) == [13]\nassert asal_carpanlar(360) == [2, 2, 2, 3, 3, 5]\n",
    },
    {
        "task_id": "TRPy/23",
        "entry_point": "en_sik_eleman",
        "prompt": 'def en_sik_eleman(liste: list):\n    """Bos olmayan listede en cok tekrar eden elemani dondur; esitlikte ilk ulasani dondur."""\n',
        "canonical_solution": "    sayac = {}\n    for x in liste:\n        sayac[x] = sayac.get(x, 0) + 1\n    return max(sayac, key=lambda k: sayac[k])\n",
        "test": "assert en_sik_eleman([1, 2, 2, 3, 3, 3]) == 3\nassert en_sik_eleman(['a', 'b', 'a']) == 'a'\nassert en_sik_eleman([5]) == 5\n",
    },
    {
        "task_id": "TRPy/24",
        "entry_point": "aralik_birlestir",
        "prompt": 'def aralik_birlestir(araliklar: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    """Cakisan [baslangic, bitis] araliklarini birlestirip baslangica gore sirali dondur."""\n',
        "canonical_solution": "    if not araliklar:\n        return []\n    sirali = sorted(araliklar)\n    sonuc = [sirali[0]]\n    for bas, bit in sirali[1:]:\n        if bas <= sonuc[-1][1]:\n            sonuc[-1] = (sonuc[-1][0], max(sonuc[-1][1], bit))\n        else:\n            sonuc.append((bas, bit))\n    return sonuc\n",
        "test": "assert aralik_birlestir([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]\nassert aralik_birlestir([(1, 4), (4, 5)]) == [(1, 5)]\nassert aralik_birlestir([]) == []\n",
    },
    {
        "task_id": "TRPy/25",
        "entry_point": "sezar_sifrele",
        "prompt": 'def sezar_sifrele(metin: str, kaydirma: int) -> str:\n    """Ingilizce alfabe harflerini (a-z, A-Z) verilen kaydirma kadar ileri kaydir; diger karakterleri oldugu gibi birak."""\n',
        "canonical_solution": '    sonuc = []\n    for c in metin:\n        if "a" <= c <= "z":\n            sonuc.append(chr((ord(c) - ord("a") + kaydirma) % 26 + ord("a")))\n        elif "A" <= c <= "Z":\n            sonuc.append(chr((ord(c) - ord("A") + kaydirma) % 26 + ord("A")))\n        else:\n            sonuc.append(c)\n    return "".join(sonuc)\n',
        "test": 'assert sezar_sifrele("abc XYZ!", 3) == "def ABC!"\nassert sezar_sifrele("Hello, World!", 5) == "Mjqqt, Btwqi!"\nassert sezar_sifrele("test", 0) == "test"\n',
    },
    {
        "task_id": "TRPy/26",
        "entry_point": "ortak_elemanlar",
        "prompt": 'def ortak_elemanlar(a: list[int], b: list[int]) -> list[int]:\n    """Iki listede ortak bulunan benzersiz elemanlari kucukten buyuge sirali dondur."""\n',
        "canonical_solution": "    return sorted(set(a) & set(b))\n",
        "test": "assert ortak_elemanlar([3, 1, 2, 2], [2, 3, 4]) == [2, 3]\nassert ortak_elemanlar([1, 2], [3, 4]) == []\n",
    },
    {
        "task_id": "TRPy/27",
        "entry_point": "maks_alt_dizi",
        "prompt": 'def maks_alt_dizi(sayilar: list[int]) -> int:\n    """Bos olmayan tam sayi listesinde en buyuk toplama sahip bitisik alt dizinin toplamini (Kadane) dondur."""\n',
        "canonical_solution": "    en_iyi = mevcut = sayilar[0]\n    for x in sayilar[1:]:\n        mevcut = max(x, mevcut + x)\n        en_iyi = max(en_iyi, mevcut)\n    return en_iyi\n",
        "test": "assert maks_alt_dizi([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert maks_alt_dizi([-5, -2, -8]) == -2\nassert maks_alt_dizi([1, 2, 3]) == 6\n",
    },
    {
        "task_id": "TRPy/28",
        "entry_point": "ters_sozluk",
        "prompt": 'def ters_sozluk(d: dict) -> dict:\n    """Sozlugun anahtar ve degerlerinin yerini degistir; ayni degere sahip anahtarlari liste olarak topla."""\n',
        "canonical_solution": "    sonuc = {}\n    for k, v in d.items():\n        sonuc.setdefault(v, []).append(k)\n    return sonuc\n",
        "test": 'assert ters_sozluk({"a": 1, "b": 2, "c": 1}) == {1: ["a", "c"], 2: ["b"]}\nassert ters_sozluk({}) == {}\n',
    },
    {
        "task_id": "TRPy/29",
        "entry_point": "kumulatif_toplam",
        "prompt": 'def kumulatif_toplam(sayilar: list[int]) -> list[int]:\n    """Listenin kumulatif (onek) toplamlarini iceren listeyi dondur."""\n',
        "canonical_solution": "    sonuc = []\n    toplam = 0\n    for x in sayilar:\n        toplam += x\n        sonuc.append(toplam)\n    return sonuc\n",
        "test": "assert kumulatif_toplam([1, 2, 3, 4]) == [1, 3, 6, 10]\nassert kumulatif_toplam([]) == []\nassert kumulatif_toplam([-1, 5, -2]) == [-1, 4, 2]\n",
    },
]


def main():
    import argparse
    import os

    repo_root = Path(os.environ.get("BILGE_REPO_ROOT", Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description="Build and self-verify the 30-task TR-Python-Eval benchmark.")
    parser.add_argument("--out", type=str, default=str(repo_root / "data" / "tr_python_eval.jsonl"))
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for t in TASKS:
        ns = {}
        exec(t["prompt"] + t["canonical_solution"] + "\n" + t["test"], ns, ns)
    with open(out, "w", encoding="utf-8") as f:
        for t in TASKS:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"Verified & saved {len(TASKS)} TR-Python tasks -> {out} | sha256={h}")


if __name__ == "__main__":
    main()
