import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import test from 'node:test'
import { getRecipePhotoUrl } from '../../frontend/src/utils/recipeImages.js'

const ROOT = path.resolve(import.meta.dirname, '..', '..')

test('every starter recipe resolves to a real existing local dish photograph', () => {
  const recipes = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'data', 'recipes', 'recipes_starter.json'), 'utf8')
  )
  assert.ok(recipes.length >= 131)

  const usedPhotos = new Set()
  for (const recipe of recipes) {
    const url = getRecipePhotoUrl(recipe)
    assert.ok(url.startsWith('/images/recipes/') && url.endsWith('.jpg'), `${recipe.id} -> ${url}`)
    const diskPath = path.join(ROOT, 'frontend', 'public', url.replace(/^\//, ''))
    assert.ok(fs.existsSync(diskPath), `Missing recipe image file: ${diskPath}`)
    usedPhotos.add(url)
  }

  assert.ok(usedPhotos.size >= 14, `Expected >= 14 distinct recipe photos, got ${usedPhotos.size}`)
})

test('visually distinct broccoli, apple salad, skillet apples, and carrot dishes get separate photos', () => {
  const recipes = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'data', 'recipes', 'recipes_starter.json'), 'utf8')
  )
  const byId = new Map(recipes.map((r) => [r.id, r]))

  const broccoli = getRecipePhotoUrl(byId.get('intl_069')) // Blistered Charred Broccoli Florets
  const appleSalad = getRecipePhotoUrl(byId.get('intl_074')) // Crisp Apple & Broccoli Crunch Salad
  const skilletApples = getRecipePhotoUrl(byId.get('intl_066')) // Crisp Skillet Roasted Apples
  const carrotRibbons = getRecipePhotoUrl(byId.get('intl_070')) // Sweet Pan-Roasted Carrot Ribbons

  assert.equal(new Set([broccoli, appleSalad, skilletApples, carrotRibbons]).size, 4)
})
