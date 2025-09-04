import {OpenAIEmbeddings } from "@langchain/openai";
import { QdrantVectorStore } from "@langchain/qdrant";
import 'dotenv/config'
import OpenAI from "openai";

const client=new OpenAI()

async function chat(){
    const userQuery='Can you tell me about debugging in nodejs with code example'

    const embeddings = new OpenAIEmbeddings({
        model: "text-embedding-3-large",
    });

    const vectorStore= await QdrantVectorStore.fromExistingCollection(
        embeddings,
        {
            url:'http://localhost:6333',
            collectionName:'nodejs-pdf'
        }
    )

    const vectorSearcher= vectorStore.asRetriever({
        k:3
    })

    const relevantChunks= await vectorSearcher.invoke(userQuery)
    // console.log("relevantChunks", relevantChunks)
    const SYSTEM_PROMPT=`
        You are an AI assistant who helps resolving user query based on the context 
        available to you from a PDF file with the content and page number.

        Only answer based on available context from file only.

        Context:
        ${JSON.stringify(relevantChunks)}
    `;

    const response = await client.chat.completions.create({
        model:'gpt-4.1-mini',
        messages:[
            {role:"system",content:SYSTEM_PROMPT},
            {role:"user", content:userQuery}
        ]
    })

    console.log(`> ${response.choices[0].message.content}`);
}

chat()