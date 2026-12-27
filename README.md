# Ağzınla yap, sesi bul

Bir sesi ağzınla taklit ediyorsun, model 542 gerçek ses içinden en yakın olanları buluyor. Adını bilmediğin bir ses efektini böyle arayabilirsin.

## Sonuç

Sınav, modelin eğitimde hiç görmediği 100 sesin taklitleriyle yapıldı. Her taklit için doğru ses 542 aday arasından arandı.

| | İlk sırada | İlk 5'te | İlk 10'da |
|---|---|---|---|
| Rastgele seçim | %0,2 | %0,9 | %1,8 |
| Hazır model, eğitimden önce | %6,9 | %16,1 | %22,3 |
| **Eğitimden sonra** | **%18,3** | **%43,3** | **%57,0** |

Sayılar tek bir eğitim koşusundan.

**Bildiği örnekler:** hapşırma, aslan kükremesi.
**Yanıldığı örnek:** anahtar şıngırtısının taklidini su sesi sandı.

## Nasıl çalışıyor

1. Her ses, *spektrogram* denen bir resme çevrilir: soldan sağa zaman, aşağıdan yukarıya kalından inceye.
2. Sesleri zaten tanıyan küçük bir model (MobileNetV3, 3 milyon ağırlık) bu resimden 960 sayılık bir "parmak izi" çıkarır.
3. Eğitimde modele her adımda 64 taklit ve 64 gerçek ses gösterilir. Her taklidi kendi gerçeğine yaklaştırması, ötekilerden uzaklaştırması istenir.
4. Ararken taklidin parmak izi bütün gerçek seslerinkiyle karşılaştırılır, en yakın beşi gösterilir.

542 sesin 400'ü eğitim, 42'si ara deneme, 100'ü sınav için ayrıldı. Ara denemedeki gelişme 10. turda durdu, o turun modeli saklandı.

## Çalıştırmak

[`model-egit.ipynb`](model-egit.ipynb) dosyasını [Google Colab](https://colab.research.google.com/)'da aç ve *Çalışma zamanı > Tümünü çalıştır* de. Ücretsiz T4 ekran kartıyla yaklaşık yarım saat sürer. Veriyi kendisi indirir (4,5 GB, Colab'ın bilgisayarına). Son kutuda mikrofonla kendi sesini deneyebilirsin.

Eğitilmiş modeli yeniden eğitmeden yüklemek için, defterin ilk dört kutusundan sonra:

```python
kayit = torch.load("ses_bulucu.pt", map_location="cuda")
model = get_model(width_mult=1.0).cuda()
model.features.load_state_dict(kayit["agirlik"])
```

## Sınırları

- Doğru sesi yarıdan fazla aramada ilk 5'e sokamıyor.
- Yalnız bu veri kümesindeki 542 sesi arıyor.
- Daha uzun eğitmek bu veriyle kazandırmadı. Gelişmesi için daha çok gerçek insan taklidi gerekiyor.

## Kaynaklar

- **Ses verisi:** [VimSketch Dataset](https://zenodo.org/records/2596911), Interactive Audio Lab, CC BY 4.0. Bu depoda ses dosyası yok.
- **Başlangıç modeli:** [EfficientAT](https://github.com/fschmid56/EfficientAT) (`mn10_as`), Florian Schmid, [MIT lisansı](kaynak-lisanslari/EfficientAT-LICENSE.txt).
- **Yöntem için bakılan çalışma:** [Improving Query-by-Vocal Imitation with Contrastive Learning and Audio Pretraining](https://arxiv.org/abs/2408.11638), Greif ve ark., 2024.

Kod Claude ile birlikte yazıldı.
