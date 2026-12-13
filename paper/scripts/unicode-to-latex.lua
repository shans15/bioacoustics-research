-- unicode-to-latex.lua
-- Pandoc Lua filter: replace Unicode symbols before the LaTeX engine sees them.
-- Str elements (prose) → LaTeX math inline; Code/CodeBlock → ASCII fallback.

local text_map = {
  ["\xE2\x86\x92"] = "$\\rightarrow$",  -- → U+2192
  ["\xE2\x86\x90"] = "$\\leftarrow$",   -- ← U+2190
  ["\xE2\x89\xa5"] = "$\\geq$",         -- ≥ U+2265
  ["\xE2\x89\xa4"] = "$\\leq$",         -- ≤ U+2264
  ["\xE2\x89\xa0"] = "$\\neq$",         -- ≠ U+2260
  ["\xCF\x84"]     = "$\\tau$",         -- τ U+03C4
  ["\xC3\x97"]     = "$\\times$",       -- × U+00D7
  ["\xE2\x89\x88"] = "$\\approx$",      -- ≈ U+2248
  ["\xE2\x9A\xA0"] = "[!]",             -- ⚠ U+26A0
  ["\xE2\x9B\x94"] = "[blocked]",       -- ⛔ U+26D4
  ["\xE2\x81\xBB"] = "$^{-}$",          -- ⁻ U+207B  (superscript minus)
  ["\xC2\xB2"]     = "$^{2}$",          -- ² U+00B2
  ["\xC2\xB3"]     = "$^{3}$",          -- ³ U+00B3
  ["\xE2\x81\xB4"] = "$^{4}$",          -- ⁴ U+2074
  ["\xE2\x81\xB6"] = "$^{6}$",          -- ⁶ U+2076
  ["\xE2\x81\xB8"] = "$^{8}$",          -- ⁸ U+2078
}

local code_map = {
  ["\xE2\x86\x92"] = "->",
  ["\xE2\x86\x90"] = "<-",
  ["\xE2\x89\xa5"] = ">=",
  ["\xE2\x89\xa4"] = "<=",
  ["\xE2\x89\xa0"] = "!=",
  ["\xCF\x84"]     = "tau",
  ["\xC3\x97"]     = "x",
  ["\xE2\x9A\xA0"] = "[!]",
  ["\xE2\x9B\x94"] = "[blocked]",       -- ⛔ U+26D4
}

local function apply_map(text, map)
  for pattern, replacement in pairs(map) do
    text = text:gsub(pattern, replacement)
  end
  return text
end

function Str(elem)
  if FORMAT:match("latex") or FORMAT:match("pdf") or FORMAT:match("beamer") then
    local new = apply_map(elem.text, text_map)
    if new ~= elem.text then
      return pandoc.RawInline("latex", new)
    end
  end
  return elem
end

function Code(elem)
  if FORMAT:match("latex") or FORMAT:match("pdf") or FORMAT:match("beamer") then
    local new = apply_map(elem.text, code_map)
    if new ~= elem.text then
      elem.text = new
      return elem
    end
  end
  return elem
end

function CodeBlock(elem)
  if FORMAT:match("latex") or FORMAT:match("pdf") or FORMAT:match("beamer") then
    local new = apply_map(elem.text, code_map)
    if new ~= elem.text then
      elem.text = new
      return elem
    end
  end
  return elem
end
