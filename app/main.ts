import OpenAI from "openai";
import type {
  ChatCompletionFunctionTool,
  ChatCompletionMessageFunctionToolCall,
  ChatCompletionMessageParam,
  ChatCompletionMessageToolCall,
} from "openai/resources/chat/completions";
import type { FunctionDefinition } from "openai/resources/shared";
import fs from "fs";

const supportedTools = Object.freeze({
  Read: "Read",
  Write: "Write",
});

type SupportedTools = (typeof supportedTools)[keyof typeof supportedTools];

function createFunctionTool(
  functionDefinition: FunctionDefinition,
): ChatCompletionFunctionTool {
  return {
    type: "function",
    function: functionDefinition,
  };
}

const readTool = createFunctionTool({
  name: supportedTools.Read,
  description: "Read and return the contents of a file",
  parameters: {
    type: "object",
    properties: {
      file_path: {
        type: "string",
        description: "The path to the file to read",
      },
    },
    required: ["file_path"],
  },
});

const writeTool = createFunctionTool({
  name: supportedTools.Write,
  description: "Write content to a file",
  parameters: {
    type: "object",
    required: ["file_path", "content"],
    properties: {
      file_path: {
        type: "string",
        description: "The path of the file to write to",
      },
      content: {
        type: "string",
        description: "The content to write to the file",
      },
    },
  },
});

async function handleFunctionTool(
  toolCall: ChatCompletionMessageFunctionToolCall,
) {
  const { name, arguments: rawArguments } = toolCall.function;
  const fnArgs = JSON.parse(rawArguments);

  switch (name as SupportedTools) {
    case supportedTools.Read:
      const { file_path: filePath } = fnArgs as { file_path: string };
      try {
        return fs.readFileSync(filePath, "utf-8");
      } catch (error) {
        console.error(`Error reading file ${filePath}:`, error);
        throw error;
      }
    case supportedTools.Write:
      const { file_path: writeFilePath, content } = fnArgs as {
        file_path: string;
        content: string;
      };
      try {
        fs.writeFileSync(writeFilePath, content, "utf-8");

        return content;
      } catch (error) {
        console.error(`Error writing to file ${writeFilePath}:`, error);
        throw error;
      }
    default:
      throw new Error(`Unsupported tool: ${name}`);
  }
}

async function handleToolCall(toolCall: ChatCompletionMessageToolCall) {
  switch (toolCall.type) {
    case "function":
      return handleFunctionTool(toolCall);
    default:
      throw new Error(`Unsupported tool type: ${toolCall.type}`);
  }
}

async function main() {
  const [, , flag, prompt] = process.argv;
  const apiKey = process.env.OPENROUTER_API_KEY;
  const baseURL =
    process.env.OPENROUTER_BASE_URL ?? "https://openrouter.ai/api/v1";

  if (!apiKey) {
    throw new Error("OPENROUTER_API_KEY is not set");
  }
  if (flag !== "-p" || !prompt) {
    throw new Error("error: -p flag is required");
  }

  const client = new OpenAI({
    apiKey: apiKey,
    baseURL: baseURL,
  });

  const messages: ChatCompletionMessageParam[] = [
    { role: "user", content: prompt },
  ];

  // Start the agent loop
  while (true) {
    // console.log("Sending messages: ", JSON.stringify(messages, null, 2));

    const response = await client.chat.completions.create({
      model: "anthropic/claude-haiku-4.5",
      messages: messages,
      tools: [readTool, writeTool],
      // max_completion_tokens: 1000,
    });

    if (!response.choices || response.choices.length === 0) {
      throw new Error("no choices in response");
    }

    // console.log("Response: ", JSON.stringify(response, null, 2));

    const message = response.choices[0].message;
    messages.push(message);
    if (message.tool_calls) {
      const toolResults = message.tool_calls.map(handleToolCall);
      for (let i = 0; i < message.tool_calls.length; i++) {
        const toolCall = message.tool_calls[i];
        const toolResult = await toolResults[i];
        messages.push({
          role: "tool",
          content: toolResult,
          tool_call_id: toolCall.id,
        });
      }
    } else {
      console.log(message.content);
      // Agent has finished, end the loop
      break;
    }
  }
}

main();
