module main

import rand
import math

import os

// =====================================================
// MINILLM LIBRARY
// =====================================================

pub struct Config {
pub:
    vocab_size int = 256
    embed_size int = 64
    hidden_size int = 128
    num_layers int = 3
    learning_rate f64 = 0.001
}

struct Layer {
mut:
    weights [][]f64
    bias    []f64
}

fn new_layer(input int, output int) Layer {
    mut w := [][]f64{len: output}
    mut b := []f64{len: output}

    for i in 0 .. output {
        w[i] = []f64{len: input}

        for j in 0 .. input {
            w[i][j] = rand.f64() * 0.2 - 0.1
        }
    }

    return Layer{
        weights: w
        bias: b
    }
}

fn (l Layer) forward(input []f64) []f64 {
    mut out := []f64{len: l.weights.len}

    for i in 0 .. l.weights.len {
        mut sum := l.bias[i]

        for j in 0 .. input.len {
            sum += input[j] * l.weights[i][j]
        }

        out[i] = sum
    }

    return out
}

fn relu(mut x []f64) {
    for i in 0 .. x.len {
        if x[i] < 0 {
            x[i] = 0
        }
    }
}

fn softmax(x []f64) []f64 {
    mut result := []f64{len: x.len}

    mut max_val := x[0]

    for v in x {
        if v > max_val {
            max_val = v
        }
    }

    mut sum := f64(0)

    for i in 0 .. x.len {
        result[i] = math.exp(x[i] - max_val)
        sum += result[i]
    }

    for i in 0 .. result.len {
        result[i] /= sum
    }

    return result
}

pub struct MiniLLM {
pub mut:
    config Config

mut:
    embeddings [][]f64
    layers     []Layer
    output     Layer
}

pub fn new_llm(cfg Config) MiniLLM {
    mut embeddings := [][]f64{len: cfg.vocab_size}

    for i in 0 .. cfg.vocab_size {
        embeddings[i] = []f64{len: cfg.embed_size}

        for j in 0 .. cfg.embed_size {
            embeddings[i][j] = rand.f64() * 0.2 - 0.1
        }
    }

    mut layers := []Layer{}

    layers << new_layer(cfg.embed_size, cfg.hidden_size)

    for _ in 1 .. cfg.num_layers {
        layers << new_layer(cfg.hidden_size, cfg.hidden_size)
    }

    return MiniLLM{
        config: cfg
        embeddings: embeddings
        layers: layers
        output: new_layer(cfg.hidden_size, cfg.vocab_size)
    }
}

pub fn (m MiniLLM) predict(token int) []f64 {
    mut x := m.embeddings[token].clone()

    for layer in m.layers {
        x = layer.forward(x)
        relu(mut x)
    }

    logits := m.output.forward(x)

    return softmax(logits)
}

pub fn (mut m MiniLLM) train(text string, epochs int) {
    for _ in 0 .. epochs {
        for i in 0 .. text.len - 1 {
            current := int(text[i])
            target := int(text[i + 1])

            probs := m.predict(current)

            error := 1.0 - probs[target]

            for j in 0 .. m.config.embed_size {
                m.embeddings[current][j] += error * m.config.learning_rate
            }
        }
    }
}

pub fn (m MiniLLM) save(path string) ! {
    mut file := os.create(path)!

    // Config
    file.write_string('${m.config.vocab_size}\n')!
    file.write_string('${m.config.embed_size}\n')!
    file.write_string('${m.config.hidden_size}\n')!
    file.write_string('${m.config.num_layers}\n')!

    // Embeddings
    for row in m.embeddings {
        for value in row {
            file.write_string('${value}\n')!
        }
    }

    // Hidden Layers
    for layer in m.layers {
        for row in layer.weights {
            for value in row {
                file.write_string('${value}\n')!
            }
        }

        for value in layer.bias {
            file.write_string('${value}\n')!
        }
    }

    // Output Layer
    for row in m.output.weights {
        for value in row {
            file.write_string('${value}\n')!
        }
    }

    for value in m.output.bias {
        file.write_string('${value}\n')!
    }

    file.close()
}

pub fn load_llm(path string) !MiniLLM {
    lines := os.read_lines(path)!

    mut idx := 0

    cfg := Config{
        vocab_size: lines[idx].int()
    }
    idx++

    cfg.embed_size = lines[idx].int()
    idx++

    cfg.hidden_size = lines[idx].int()
    idx++

    cfg.num_layers = lines[idx].int()
    idx++

    mut model := new_llm(cfg)

    // Embeddings
    for i in 0 .. cfg.vocab_size {
        for j in 0 .. cfg.embed_size {
            model.embeddings[i][j] = lines[idx].f64()
            idx++
        }
    }

    // Layers
    for layer_idx in 0 .. model.layers.len {
        for i in 0 .. model.layers[layer_idx].weights.len {
            for j in 0 .. model.layers[layer_idx].weights[i].len {
                model.layers[layer_idx].weights[i][j] = lines[idx].f64()
                idx++
            }
        }

        for i in 0 .. model.layers[layer_idx].bias.len {
            model.layers[layer_idx].bias[i] = lines[idx].f64()
            idx++
        }
    }

    // Output
    for i in 0 .. model.output.weights.len {
        for j in 0 .. model.output.weights[i].len {
            model.output.weights[i][j] = lines[idx].f64()
            idx++
        }
    }

    for i in 0 .. model.output.bias.len {
        model.output.bias[i] = lines[idx].f64()
        idx++
    }

    return model
}

fn sample(prob []f64) int {
    r := rand.f64()

    mut cumulative := f64(0)

    for i, p in prob {
        cumulative += p

        if r <= cumulative {
            return i
        }
    }

    return prob.len - 1
}

pub fn (m MiniLLM) generate(prompt string, length int) string {
    mut result := prompt

    mut token := if prompt.len > 0 {
        int(prompt[prompt.len - 1])
    } else {
        32
    }

    for _ in 0 .. length {
        next := sample(m.predict(token))

        result += rune(next).str()

        token = next
    }

    return result
}

// =====================================================
// MAIN
// =====================================================

fn main() {
    mut llm := new_llm(Config{
        embed_size: 256
        hidden_size: 512
        num_layers: 6
        learning_rate: 0.0005
    })

    corpus := "
hello there
how are you
my name is minillm
v language is awesome
artificial intelligence is interesting
machine learning is powerful
cats are cute
dogs are friendly
the sky is blue
the sun is bright
programming is fun
"

    println("Training...")

    llm.train(corpus, 1000)

    println("Training complete.")

    println("")
    println("Generated:")
    println(llm.generate("hello", 120))
}