/**
 * Maps every starter recipe by ID and dish semantics onto matching real
 * dish photography in `/images/recipes/`, with clean SVG category fallbacks.
 */

const RECIPE_PHOTO_BY_ID = {
  // Indian Collection
  ind_001: '/images/recipes/breakfast.jpg',
  ind_002: '/images/recipes/breakfast.jpg',
  ind_003: '/images/recipes/potato_skillet.jpg',
  ind_004: '/images/recipes/curry.jpg',
  ind_005: '/images/recipes/curry.jpg',
  ind_006: '/images/recipes/curry.jpg',
  ind_007: '/images/recipes/curry.jpg',
  ind_008: '/images/recipes/potato_skillet.jpg',
  ind_009: '/images/recipes/curry.jpg',
  ind_010: '/images/recipes/ratatouille_skillet.jpg',
  ind_011: '/images/recipes/ratatouille_skillet.jpg',
  ind_012: '/images/recipes/snack_tikka.jpg',
  ind_013: '/images/recipes/snack_tikka.jpg',
  ind_014: '/images/recipes/snack_tikka.jpg',
  ind_015: '/images/recipes/snack_tikka.jpg',
  ind_016: '/images/recipes/curry.jpg',
  ind_017: '/images/recipes/curry.jpg',
  ind_018: '/images/recipes/curry.jpg',
  ind_019: '/images/recipes/curry.jpg',
  ind_020: '/images/recipes/curry.jpg',
  ind_021: '/images/recipes/rice_bowl.jpg',
  ind_022: '/images/recipes/rice_bowl.jpg',
  ind_023: '/images/recipes/snack_tikka.jpg',
  ind_024: '/images/recipes/snack_tikka.jpg',
  ind_025: '/images/recipes/snack_tikka.jpg',
  ind_026: '/images/recipes/salad.jpg',
  ind_027: '/images/recipes/salad.jpg',
  ind_028: '/images/recipes/soup_bowl.jpg',
  ind_029: '/images/recipes/curry.jpg',
  ind_030: '/images/recipes/rice_bowl.jpg',
  ind_031: '/images/recipes/rice_bowl.jpg',
  ind_032: '/images/recipes/rice_bowl.jpg',
  ind_033: '/images/recipes/salad.jpg',
  ind_034: '/images/recipes/soup_bowl.jpg',
  ind_035: '/images/recipes/breakfast.jpg',
  ind_036: '/images/recipes/potato_skillet.jpg',
  ind_037: '/images/recipes/main.jpg',
  ind_038: '/images/recipes/carrot_roasted.jpg',
  ind_039: '/images/recipes/snack_tikka.jpg',
  ind_040: '/images/recipes/curry.jpg',
  ind_041: '/images/recipes/curry.jpg',
  ind_042: '/images/recipes/curry.jpg',
  ind_043: '/images/recipes/chicken_skillet.jpg',
  ind_044: '/images/recipes/beverage_glass.jpg',
  ind_045: '/images/recipes/beverage_glass.jpg',
  ind_046: '/images/recipes/snack_tikka.jpg',
  ind_047: '/images/recipes/snack_tikka.jpg',
  ind_048: '/images/recipes/rice_bowl.jpg',
  ind_049: '/images/recipes/curry.jpg',
  ind_050: '/images/recipes/soup_bowl.jpg',
  ind_051: '/images/recipes/broccoli_florets.jpg',
  ind_052: '/images/recipes/apple_crunch_salad.jpg',
  ind_053: '/images/recipes/salad.jpg',

  // International Collection
  intl_001: '/images/recipes/pasta.jpg',
  intl_002: '/images/recipes/tomato_dish.jpg',
  intl_003: '/images/recipes/tomato_dish.jpg',
  intl_004: '/images/recipes/rice_bowl.jpg',
  intl_005: '/images/recipes/soup_bowl.jpg',
  intl_006: '/images/recipes/pasta.jpg',
  intl_007: '/images/recipes/pasta.jpg',
  intl_008: '/images/recipes/snack_tikka.jpg',
  intl_009: '/images/recipes/shakshuka.jpg',
  intl_010: '/images/recipes/salad.jpg',
  intl_011: '/images/recipes/snack_tikka.jpg',
  intl_012: '/images/recipes/snack_tikka.jpg',
  intl_013: '/images/recipes/chicken_skillet.jpg',
  intl_014: '/images/recipes/chicken_skillet.jpg',
  intl_015: '/images/recipes/breakfast.jpg',
  intl_016: '/images/recipes/breakfast.jpg',
  intl_017: '/images/recipes/banana_bowl.jpg',
  intl_018: '/images/recipes/banana_bowl.jpg',
  intl_019: '/images/recipes/fruit_bowl.jpg',
  intl_020: '/images/recipes/roasted_apples.jpg',
  intl_021: '/images/recipes/fruit_bowl.jpg',
  intl_022: '/images/recipes/fruit_bowl.jpg',
  intl_023: '/images/recipes/beverage_glass.jpg',
  intl_024: '/images/recipes/rice_bowl.jpg',
  intl_025: '/images/recipes/snack_tikka.jpg',
  intl_026: '/images/recipes/tomato_dish.jpg',
  intl_027: '/images/recipes/chicken_skillet.jpg',
  intl_028: '/images/recipes/breakfast.jpg',
  intl_029: '/images/recipes/main.jpg',
  intl_030: '/images/recipes/chicken_skillet.jpg',
  intl_031: '/images/recipes/ratatouille_skillet.jpg',
  intl_032: '/images/recipes/rice_bowl.jpg',
  intl_033: '/images/recipes/soup_bowl.jpg',
  intl_034: '/images/recipes/main.jpg',
  intl_035: '/images/recipes/chicken_skillet.jpg',
  intl_036: '/images/recipes/ratatouille_skillet.jpg',
  intl_037: '/images/recipes/soup_bowl.jpg',
  intl_038: '/images/recipes/soup_bowl.jpg',
  intl_039: '/images/recipes/soup_bowl.jpg',
  intl_040: '/images/recipes/soup_bowl.jpg',
  intl_041: '/images/recipes/soup_bowl.jpg',
  intl_042: '/images/recipes/carrot_roasted.jpg',
  intl_043: '/images/recipes/potato_skillet.jpg',
  intl_044: '/images/recipes/shakshuka.jpg',
  intl_045: '/images/recipes/salad.jpg',
  intl_046: '/images/recipes/apple_crunch_salad.jpg',
  intl_047: '/images/recipes/salad.jpg',
  intl_048: '/images/recipes/broccoli_florets.jpg',
  intl_049: '/images/recipes/apple_crunch_salad.jpg',
  intl_050: '/images/recipes/ratatouille_skillet.jpg',
  intl_051: '/images/recipes/tomato_dish.jpg',
  intl_052: '/images/recipes/pasta.jpg',
  intl_053: '/images/recipes/curry.jpg',
  intl_054: '/images/recipes/chicken_skillet.jpg',
  intl_055: '/images/recipes/potato_skillet.jpg',
  intl_056: '/images/recipes/salad.jpg',
  intl_057: '/images/recipes/pasta.jpg',
  intl_058: '/images/recipes/potato_skillet.jpg',
  intl_059: '/images/recipes/snack_tikka.jpg',
  intl_060: '/images/recipes/salad.jpg',
  intl_061: '/images/recipes/snack_tikka.jpg',
  intl_062: '/images/recipes/fruit_bowl.jpg',
  intl_063: '/images/recipes/beverage_glass.jpg',
  intl_064: '/images/recipes/chicken_skillet.jpg',
  intl_065: '/images/recipes/banana_bowl.jpg',
  intl_066: '/images/recipes/roasted_apples.jpg',
  intl_067: '/images/recipes/beverage_glass.jpg',
  intl_068: '/images/recipes/fruit_bowl.jpg',
  intl_069: '/images/recipes/broccoli_florets.jpg',
  intl_070: '/images/recipes/carrot_roasted.jpg',
  intl_071: '/images/recipes/salad.jpg',
  intl_072: '/images/recipes/broccoli_florets.jpg',
  intl_073: '/images/recipes/main.jpg',
  intl_074: '/images/recipes/apple_crunch_salad.jpg',
  intl_075: '/images/recipes/roasted_apples.jpg',
  intl_076: '/images/recipes/fruit_bowl.jpg',
  intl_077: '/images/recipes/apple_crunch_salad.jpg',
  intl_078: '/images/recipes/carrot_roasted.jpg',
}

const CATEGORY_PHOTO_MAP = {
  Breakfast: '/images/recipes/breakfast.jpg',
  'Pasta & Noodles': '/images/recipes/pasta.jpg',
  Salad: '/images/recipes/salad.jpg',
  Curry: '/images/recipes/curry.jpg',
  'Rice & Grains': '/images/recipes/rice_bowl.jpg',
  Soup: '/images/recipes/soup_bowl.jpg',
  'Beverage & Dessert': '/images/recipes/beverage_glass.jpg',
  'Snack & Appetizer': '/images/recipes/snack_tikka.jpg',
  'Stir-Fry': '/images/recipes/main.jpg',
  'Main Course': '/images/recipes/chicken_skillet.jpg',
}

const CATEGORY_SVG_MAP = {
  Breakfast: '/recipes/breakfast.svg',
  'Pasta & Noodles': '/recipes/pasta.svg',
  Curry: '/recipes/curry.svg',
  Salad: '/recipes/salad.svg',
  'Rice & Grains': '/recipes/rice.svg',
  Soup: '/recipes/soup.svg',
  'Stir-Fry': '/recipes/stir_fry.svg',
  'Main Course': '/recipes/main.svg',
  'Snack & Appetizer': '/recipes/snack.svg',
  'Beverage & Dessert': '/recipes/beverage.svg',
}

export function getRecipeFallbackSvg(recipe) {
  if (recipe?.category && CATEGORY_SVG_MAP[recipe.category]) {
    return CATEGORY_SVG_MAP[recipe.category]
  }
  return recipe?.image_url || '/recipes/main.svg'
}

export function getRecipePhotoUrl(recipe) {
  if (recipe?.id && RECIPE_PHOTO_BY_ID[recipe.id]) {
    return RECIPE_PHOTO_BY_ID[recipe.id]
  }

  const name = (recipe?.name || '').toLowerCase()
  const category = recipe?.category || ''

  if (/\b(juice|refresher|cooler|lassi|chai|smoothie|detox water)\b/.test(name)) {
    return '/images/recipes/beverage_glass.jpg'
  }
  if (/\b(soup|broth|stew|rasam)\b/.test(name) || category === 'Soup') {
    return '/images/recipes/soup_bowl.jpg'
  }
  if (/\b(pulao|biryani|fried rice|khichdi|rice|risotto)\b/.test(name) || category === 'Rice & Grains') {
    return '/images/recipes/rice_bowl.jpg'
  }
  if (/\b(pasta|spaghetti|noodle)\b/.test(name) || category === 'Pasta & Noodles') {
    return '/images/recipes/pasta.jpg'
  }
  if (/\b(shakshuka|frittata)\b/.test(name)) {
    return '/images/recipes/shakshuka.jpg'
  }
  if (/\b(pancake)\b/.test(name)) {
    return '/images/recipes/banana_bowl.jpg'
  }
  if (/\b(roasted apple|caramelized apple|warm oats)\b/.test(name)) {
    return '/images/recipes/roasted_apples.jpg'
  }
  if (/\b(apple)\b/.test(name) && /\b(salad|slaw|broccoli|koshimbir)\b/.test(name)) {
    return '/images/recipes/apple_crunch_salad.jpg'
  }
  if (/\b(salad|slaw|koshimbir|kachumber|raita)\b/.test(name) || category === 'Salad') {
    return '/images/recipes/salad.jpg'
  }
  if (/\b(broccoli)\b/.test(name) && !/\b(carrot|apple|medley|stir)\b/.test(name)) {
    return '/images/recipes/broccoli_florets.jpg'
  }
  if (/\b(carrot)\b/.test(name) && !/\b(broccoli|medley|stir)\b/.test(name)) {
    return '/images/recipes/carrot_roasted.jpg'
  }
  if (/\b(potato|aloo|hash brown)\b/.test(name)) {
    return '/images/recipes/potato_skillet.jpg'
  }
  if (/\b(curry|paneer|dal|masala|sambar)\b/.test(name) || category === 'Curry') {
    return '/images/recipes/curry.jpg'
  }
  if (/\b(omelette|scramble|egg)\b/.test(name)) {
    return '/images/recipes/breakfast.jpg'
  }
  if (/\b(chicken|fish)\b/.test(name)) {
    return '/images/recipes/chicken_skillet.jpg'
  }

  if (CATEGORY_PHOTO_MAP[category]) {
    return CATEGORY_PHOTO_MAP[category]
  }
  return getRecipeFallbackSvg(recipe)
}
