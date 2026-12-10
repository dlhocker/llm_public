# llm_public
personal llm projects

## Aerial circus classification app
I have a part time hobby as an aerial circus performer, and an unfortunate downside to training is that you are constantly filling up your phone with training videos. After a while, they outlive their purpose (to promote yourself on social media, track progress, or act as a library of moves), and you often need to compress them or outright delete them. What's also useful is if you can add little notes to yourself or annotate the videos in the metadata for later searching.

What I'm finding is that even though I'm pretty diligent about curating, compressing, and deleting my videos, things ultimately fall through the cracks. AND: there is such a huge backlog (2-3 years) of videos that I need to sort through. Even a month of videos can take a few hours to manually curate. Moreover, the iPhone search engine for videos has been getting a bit less reliable over the years, and unless your metadata is very clear on the move you are looking for, it is hard to find old videos in your Photos library. 

SO, I'm building a little proof-of-principle app that will automatically classify my aerial videos for me, and coupling that with a text-2-sql assistant that will help me filter out the videos that I still need to compress, and finally compress or delete them. and eventually, I'd like it to add in more useful classifications about the moves based on my human feedback. What I'll go through in this readme is general framing of my classification problem, and then some results after I fine-tuned my network. The ultimate goal is to make an edge device LLM-based app that will do all of this offline, and this is showing the first bits of the process. The demo code for training using a QLoRA superfized fine-tuning approach is the int he demo folder, same as the run code

### the data: multimodal video + metadata from iPhone videos
The main goal will be to classify the apparatus being trained on in each video, as it is the coarsest-grained information about the type of training in the video. I kept the data to 5 unique apparatus: 1. Lyra (L) or aerial hoop, 2. Rope (R) or cord Lisse, 3. Silks (S), Trapeze (T), and straps (K). Below are some examples gifs of a few of the training videos
<p align="center">
<img src="./aerial_app/data/silks_sample.gif" alt="Silks" width="24%" />
<img src="./aerial_app/data/hoop_sample.gif " alt="Lyra" width="24%" />
<img src="./aerial_app/data/rope_sample.gif" alt="Rope" width="24%" />
<img src="./aerial_app/data/silks_distractor_sample.gif" alt="Rope" width="24%" />
</p>


What's interesting about this classification problem is all of the overlap between the apparatus and in the videos themselves: Rope moves look a lot like silks moves because they are both vertical, fabric-based apparatus. The main difference is that silks has two pieces of fabric, but many moves will often them together as one big bundle. Lyra seems distinct becuase its shape (being a literal steel hoop), but it also has a fabric element above it that is performed on as well. Trapeze honestly looks a lot like Lyra. And then the training environments can matter as well. I tend to train specific apparatus at different gyms, but there are exceptions where I do multiple in one place. There's also variety in what is happening in the background (sometimes people are training silks while I am training rope). There is also sometimes distractor text from the video being a social media post. While seemingly a simple classification problem, it's a complex dataset.

### Training
The details of the training are in the demo code, but the short version is that I used a multimodal-capable LLM (Gemma 4) to do supervised fine-tuning using QLoRA so that the LLM can eventually function on an edge device. I worked with instruction-tuned models because I eventually want this LLM to sync more naturally with natural language requests form a use. I chose to do multimodal training with videos and the extracted metadata because I wanted to capture any potential structure about where I tend to train (gps data), as well as any compression or frame rates I might have used. 

### Evaluation
Before training, I did a rough evaluation by spot checking some videos, just to see what the base performance was like. I checked it without any system prompting about one explicit category, as well as with the full prompt. Out-of-the box, the LLM was in the ballpark, but missed the correct category. Sometimes it's unprompted response was actually quite close, even though its label was wrong (it saw silks when unprompted to give a label, but classified as "trapeze"), but other times it saw something else entirely (a "hammock" or "sling" in the Lyra video is wrong, and is actually an additional apparatus now shown in these videos)

The overall performance all datasets was bad:
```
Untrained performance:

training set accuracy
0.2054794520547945
validation set accuracy
0.2857142857142857
out-of-distribution test data accuracy
0.391304347826087
```

<p align="center">
<img src="./aerial_app/data/silks_wrong.gif" alt="Silks" width="24%" />

```The apparatus being trained on in the video is a **still** or a **swing** (specifically, a type of **aerial apparatus** or **gymnastic apparatus**).\n\nThe movements shown involve a person hanging from a thick red fabric (the still) while performing acrobatic or gymnastic maneuvers, such as a flip or a swing.```

```Predicted category:T```


<p align="center">
<img src="./aerial_app/data/hoop_wrong.gif" alt="Lyra" width="24%" />
</p>

```The apparatus being trained on in the video is a **hammock** (or a swing).```

```Predicted category:T```


After training, labels looked pretty good: even though the responses without a system prompt to label were still not quite right

```
Post training performance:

training set accuracy
0.958904109589041
validation set accuracy
0.8214285714285714
out-of-distribution test data accuracy
0.5652173913043478
```

For the silks video:
<p align="center">
<img src="./aerial_app/data/silks_wrong.gif" alt="Silks" width="24%" />
  
```The apparatus being trained on in the video is a **hammock** (or a similar type of fabric/rope swing).```

```Predicted category:S```

For the Lyra video:

<p align="center">
<img src="./aerial_app/data/hoop_wrong.gif" alt="Lyra" width="24%" />
</p>

```The apparatus being trained on in the video is a **hammock** or a **swing**.```

```Predicted category:L```


Confusion matrices on the validation showed that it wasn't pathologically missing a particular type (though it did hallucinate a new label for some reason). It only missing 5 samples. When I looked at those labels and images, some of it makes a bit of sense why they were missed, while others do not. 

<p align="center">
<img src="./aerial_app/data/confusion_val.png" alt="Lyra" width="50%" />
</p>

<p align="center">
<img src="./aerial_app/data/wrongpred_1.png" alt="wrongpred_1" width="50%" />

<img src="./aerial_app/data/wrongpred_2.png" alt="wrongpred_2" width="50%" />

<img src="./aerial_app/data/wrongpred_3.png" alt="wrongpred_3" width="50%" />

<img src="./aerial_app/data/wrongpred_4.png" alt="wrongpred_4" width="50%" />

<img src="./aerial_app/data/wrongpred_5.png" alt="wrongpred_5" width="50%" />

</p>
